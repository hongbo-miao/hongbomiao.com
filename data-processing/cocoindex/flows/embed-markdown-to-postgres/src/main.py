import os
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import asyncpg
import cocoindex as coco
from cocoindex.connectors import localfs, postgres
from cocoindex.ops.sentence_transformers import SentenceTransformerEmbedder
from cocoindex.ops.text import RecursiveSplitter
from cocoindex.resources.file import FileLike, PatternFilePathMatcher
from numpy.typing import NDArray

DATABASE = coco.ContextKey[asyncpg.Pool]("database")
EMBEDDER = coco.ContextKey[SentenceTransformerEmbedder]("embedder", detect_change=True)


@dataclass
class DocumentEmbedding:
    filename: str
    chunk_start: int
    chunk_end: int
    text: str
    embedding: Annotated[NDArray, EMBEDDER]


@coco.lifespan
async def provide_resources(builder: coco.EnvironmentBuilder) -> AsyncIterator[None]:
    async with asyncpg.create_pool(os.environ["COCOINDEX_DATABASE_URL"]) as pool:
        builder.provide(DATABASE, pool)
        builder.provide(
            EMBEDDER,
            SentenceTransformerEmbedder("sentence-transformers/all-MiniLM-L6-v2"),
        )
        yield


@coco.fn(memo=True)
async def embed_file(
    file: FileLike,
    table: postgres.TableTarget[DocumentEmbedding],
) -> None:
    chunks = RecursiveSplitter().split(
        await file.read_text(),
        chunk_size=2000,
        chunk_overlap=500,
        language="markdown",
    )
    embedder = coco.use_context(EMBEDDER)
    for chunk in chunks:
        table.declare_row(
            row=DocumentEmbedding(
                filename=str(file.file_path.path),
                chunk_start=chunk.start.char_offset,
                chunk_end=chunk.end.char_offset,
                text=chunk.text,
                embedding=await embedder.embed(chunk.text),
            ),
        )


@coco.fn
async def embed_markdown_to_postgres(source_dir: Path) -> None:
    table = await postgres.mount_table_target(
        DATABASE,
        table_name="document_embeddings",
        table_schema=await postgres.TableSchema.from_class(
            DocumentEmbedding,
            primary_key=["filename", "chunk_start"],
        ),
    )
    table.declare_vector_index(column="embedding", metric="cosine", method="hnsw")

    files = localfs.walk_dir(
        source_dir,
        recursive=True,
        path_matcher=PatternFilePathMatcher(included_patterns=["**/*.md"]),
    )
    await coco.mount_each(embed_file, files.items(), table)


app = coco.App(
    coco.AppConfig(name="EmbedMarkdownToPostgres"),
    embed_markdown_to_postgres,
    source_dir=Path("data"),
)
