import asyncio
from types import SimpleNamespace

import faiss
import main
import numpy as np
from pydantic_ai.models.test import TestModel


class TestAskQuestion:
    def test_answers_with_retrieved_context(self) -> None:
        embeddings = np.eye(2, dtype=np.float32)
        index = faiss.IndexFlatIP(2)
        index.add(embeddings)
        pdf_context = main.PDFContext(
            chunks=["Gravity", "Light"],
            faiss_index=index,
            embeddings=embeddings,
            model=SimpleNamespace(encode=lambda _: embeddings[:1]),
        )
        model = TestModel(custom_output_args={"answer": "Gravity is a force."})

        with main.chat_agent.override(model=model):
            response = asyncio.run(main.ask_question(pdf_context, "What is gravity?"))

        assert response.answer == "Gravity is a force."
