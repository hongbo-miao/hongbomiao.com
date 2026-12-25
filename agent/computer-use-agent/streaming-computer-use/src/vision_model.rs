use std::iter;
use std::path::Path;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, ensure};
use image::RgbImage;
use pmetal_cache::kv_cache::KVCache;
use pmetal_data::Tokenizer;
use pmetal_data::qwen_vl_processing::{ProcessedMedia, QwenVlProcessor};
use pmetal_models::DynamicModel;
use pmetal_models::architectures::qwen3::Qwen3ForCausalLM;
use pmetal_models::architectures::qwen3_5_vision::{
    EncodedMedia, MropePositions, Qwen3_5MultimodalConfig, Qwen3_5VisionModel, load_visual_tensors,
    rope_index,
};
use pmetal_models::dispatcher::DynamicModelLoadOptions;
use pmetal_runtime::CompiledFn;
use pmetal_runtime::compat::{Array, ops};

use crate::board::{PICTURE_HEIGHT, PICTURE_WIDTH};

const CONTEXT_SIZE: usize = 4096;
/// A position has a time, a row and a column
const POSITION_AXES: usize = 3;

/// What to ask about a picture. The picture comes right after the instructions.
pub struct Question<'a> {
    pub after_picture: &'a str,
    /// The model continues from here
    pub answer_start: &'a str,
    pub max_answer_tokens: usize,
    /// Returns what has to follow the unfinished answer, so that the model does not have to write it
    pub certain_text: Option<fn(&str) -> &'static str>,
}

pub struct Answer {
    /// What follows the start of the answer
    pub text: String,
    pub look: Duration,
    pub read: Duration,
    pub write: Duration,
}

pub struct VisionModel {
    model: DynamicModel,
    vision: Vision,
    tokenizer: Tokenizer,
    cache: KVCache,
    instructions: String,
    instruction_tokens: Vec<u32>,
}

impl VisionModel {
    pub fn new(directory: &Path) -> Result<Self> {
        let model = DynamicModel::load_with_options(
            directory,
            DynamicModelLoadOptions {
                // Without this, the 4-bit model is unpacked and writes almost three times slower
                keep_quantized: true,
                ..DynamicModelLoadOptions::default()
            },
        )?;
        let tokenizer = Tokenizer::from_model_dir(directory)?;
        let cache = model.create_cache(CONTEXT_SIZE);
        Ok(Self {
            model,
            vision: Vision::load(directory)?,
            tokenizer,
            cache,
            instructions: String::new(),
            instruction_tokens: vec![],
        })
    }

    /// Read the instructions once, so that every answer can reuse them.
    pub fn read_instructions(&mut self, instructions: &str) -> Result<()> {
        instructions.clone_into(&mut self.instructions);
        self.instruction_tokens = self.tokenizer.encode(instructions)?;
        self.cache.reset();
        let model = to_qwen3(&mut self.model)?;
        let embeddings = model.embed_tokens(&to_token_array(&self.instruction_tokens)?)?;
        model
            .forward_embeddings_last(&embeddings, None, Some(&mut self.cache), None)?
            .try_eval()?;
        Ok(())
    }

    /// `is_finished` gets the unfinished answer after every step, and can end it.
    pub fn answer(
        &mut self,
        image: &RgbImage,
        question: &Question,
        mut is_finished: impl FnMut(&str) -> Result<bool>,
    ) -> Result<Answer> {
        let look_started_at = Instant::now();
        let picture = self.vision.processor.preprocess_image(image)?;
        let picture_token_count = picture.num_tokens(self.vision.config.vision.spatial_merge_size);
        let prompt = format!(
            "{}<|vision_start|><|image_pad|><|vision_end|>{}<|im_end|>\n<|im_start|>assistant\n{}",
            self.instructions, question.after_picture, question.answer_start
        );
        let tokens = self
            .tokenizer
            .encode(&prompt)?
            .into_iter()
            .flat_map(|token| {
                let is_picture = token == self.vision.config.image_token_id;
                iter::repeat_n(token, if is_picture { picture_token_count } else { 1 })
            })
            .collect::<Vec<_>>();
        let instruction_count = self.instruction_tokens.len();
        ensure!(
            tokens.starts_with(&self.instruction_tokens),
            "the prompt does not start with the instructions"
        );
        let encoded = self.vision.look(&tokens, &picture)?;
        let look = look_started_at.elapsed();

        let read_started_at = Instant::now();
        // Forget the last picture and answer, and keep the instructions
        let old_token_count = self.cache.seq_len() - instruction_count;
        ensure!(
            self.cache.rollback(old_token_count) == old_token_count,
            "the prompt cache cannot go back to the instructions"
        );
        let model = to_qwen3(&mut self.model)?;
        let new_tokens = &tokens[instruction_count..];
        let text_embeddings = model.embed_tokens(&to_token_array(new_tokens)?)?;
        let picture_details =
            encoded.scatter_deepstack(new_tokens, &self.vision.config, text_embeddings.dtype())?;
        let logits = model.forward_embeddings_last(
            &encoded.merge(&text_embeddings, new_tokens, &self.vision.config)?,
            Some(&positions_from(&encoded.positions, instruction_count)?),
            Some(&mut self.cache),
            picture_details
                .as_ref()
                .map(|(mask, features)| (mask, features.as_slice())),
        )?;
        let mut token = pick_token(&logits);
        token.try_eval()?;
        let read = read_started_at.elapsed();

        let write_started_at = Instant::now();
        let mut text = String::new();
        let mut token_count = 0;
        let mut position = encoded.positions.next_position;
        let mut read_next = |tokens: &Array| -> Result<Array> {
            let next_position = position + tokens.dim(1);
            let positions: Vec<_> = (position..next_position).collect();
            position = next_position;
            let embeddings = model.embed_tokens(tokens)?;
            let next_token = pick_token(&model.forward_embeddings_last(
                &embeddings,
                Some(&Array::from_i32_slice(&positions)),
                Some(&mut self.cache),
                None,
            )?);
            ops::async_eval([&next_token]);
            Ok(next_token)
        };
        while token_count < question.max_answer_tokens {
            // Without skipping, the GPU can start on the next token before this one is known
            let early_token = if question.certain_text.is_some() {
                None
            } else {
                Some(read_next(&token)?)
            };
            let mut new_tokens = vec![token.item_u32()];
            token_count += 1;
            text += &self.tokenizer.decode(&new_tokens)?;
            if let Some(certain_text) = question.certain_text {
                // The model reads this together with its last token, instead of writing it step by step
                let certain = certain_text(&text);
                if !certain.is_empty() {
                    new_tokens.extend(self.tokenizer.encode(certain)?);
                    text += certain;
                }
            }
            if is_finished(&text)? {
                break;
            }
            token = match early_token {
                Some(token) => token,
                None => read_next(&to_token_array(&new_tokens)?)?,
            };
        }
        Ok(Answer {
            text,
            look,
            read,
            write: write_started_at.elapsed(),
        })
    }
}

fn to_qwen3(model: &mut DynamicModel) -> Result<&mut Qwen3ForCausalLM> {
    model.as_qwen3_mut().context("this is not a Qwen3 model")
}

struct Vision {
    config: Qwen3_5MultimodalConfig,
    processor: QwenVlProcessor,
    /// How many patches a picture has in time, height and width
    grid: [usize; 3],
    merged_tower: CompiledFn,
}

impl Vision {
    fn load(directory: &Path) -> Result<Self> {
        let config = Qwen3_5MultimodalConfig::from_model_dir(directory)?;
        let processor = QwenVlProcessor::from_model_dir(directory)?;
        let grid = processor
            .preprocess_image(&RgbImage::new(PICTURE_WIDTH, PICTURE_HEIGHT))?
            .grid_thw;

        let mut weights = load_visual_tensors(directory)?;
        for (name, weight) in &mut weights {
            // MLX model files keep the colors last here, and PMetal expects them first and flattened
            if name.ends_with("patch_embed.proj.weight") && weight.ndim() == 5 {
                *weight = weight
                    .transpose_axes(&[0, 4, 1, 2, 3])
                    .reshape(&[weight.dim(0), config.vision.patch_dim().try_into()?]);
            }
        }
        let mut tower = Qwen3_5VisionModel::new(config.vision.clone())?;
        tower.load_weights(weights)?;

        // PMetal runs the many small GPU steps one by one. Merging them makes looking much faster.
        let output_count = 1 + config.vision.deepstack_visual_indexes.len();
        let merged_tower = CompiledFn::new(output_count, false, move |inputs| {
            let (features, details) = tower
                .forward_with_deepstack(&inputs[0], &[grid])
                .expect("the picture has the size that the tower was prepared for");
            iter::once(features).chain(details).collect()
        })?;
        Ok(Self {
            config,
            processor,
            grid,
            merged_tower,
        })
    }

    fn look(&mut self, tokens: &[u32], picture: &ProcessedMedia) -> Result<EncodedMedia> {
        ensure!(
            picture.grid_thw == self.grid,
            "the picture does not have the size that the tower was prepared for"
        );
        let patches = Array::from_f32_slice(
            &picture.pixel_values,
            &[
                picture.num_patches().try_into()?,
                self.config.vision.patch_dim().try_into()?,
            ],
        );
        let mut outputs = self.merged_tower.call(&[&patches])?.into_iter();
        let features = outputs.next().context("the tower returned nothing")?;
        // This runs the whole tower
        features.try_eval()?;
        Ok(EncodedMedia {
            image_features: Some(features),
            video_features: None,
            deepstack_features: outputs.map(|details| vec![details]).collect(),
            positions: rope_index(
                tokens,
                &[self.grid],
                &[],
                self.config.vision.spatial_merge_size,
                self.config.image_token_id,
                self.config.video_token_id,
            )?,
        })
    }
}

fn to_token_array(tokens: &[u32]) -> Result<Array> {
    Ok(Array::from_u32_slice(
        tokens,
        &[1, tokens.len().try_into()?],
    ))
}

fn positions_from(positions: &MropePositions, start: usize) -> Result<Array> {
    let values: Vec<i32> = positions
        .positions
        .chunks(positions.len)
        .flat_map(|axis| &axis[start..])
        .copied()
        .collect();
    let shape = [
        POSITION_AXES.try_into()?,
        (positions.len - start).try_into()?,
    ];
    Ok(Array::from_i32_slice_shaped(&values, &shape))
}

fn pick_token(logits: &Array) -> Array {
    ops::argmax_axis(logits, -1).reshape(&[1, 1])
}
