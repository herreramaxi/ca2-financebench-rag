import asyncio
import json
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from langchain_core.callbacks import CallbackManager
from langsmith import Client
from langchain.chat_models import BaseChatModel
from ragas import EvaluationDataset, RunConfig, aevaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import AnswerCorrectness, Faithfulness, LLMContextRecall
from tqdm import tqdm
from ca2_rag.evaluation.langsmith_dataset_manager import LangSmithDatasetManager
from ca2_rag.evaluation.shared import EvalConfig
from ca2_rag.llm import get_embeddings, get_llm
from ca2_rag.utils import create_experiments_folder_for
    
@dataclass
class RagasEvaluationPipeline:
    evaluation_model: BaseChatModel
    dataset_manager: LangSmithDatasetManager    
    experiment_name:str
    client: Client  = Client()
    experiments_folder:str = "evaluations" 
    rag_predictions_file:str= "rag_predictions.jsonl"
    override_predictions:bool =False
    
    def rag_target(self, inputs: dict, config: EvalConfig, model: BaseChatModel) -> dict:
        response, retrieved_docs = config.generation_pipeline.invoke(inputs["question"], config.k_results, model)
        page_contents =[ doc.page_content for doc in retrieved_docs]
        
        return {
            "response": response.text,
            "retrieved_contexts" : page_contents
        }

    async def evaluator_rag(
        self, inputs: dict, outputs: dict, reference_outputs: dict
    ) -> dict:
        evaluation_dataset = EvaluationDataset.from_list([
            {
                "user_input": inputs["question"],
                "retrieved_contexts": outputs["retrieved_contexts"],
                "response": outputs["response"],
                "reference": reference_outputs["reference"]
            }  
        ])
        
        evaluator_llm = LangchainLLMWrapper(
            self.evaluation_model,
            bypass_n=True,
            bypass_temperature=True,
        )

        my_run_config = RunConfig(
            max_workers=3,       # Allow the three metrics for a row to overlap.
            timeout=240,         # Default is 180s. Lowering this prevents hung requests from stalling a run.
            max_retries=3,       # Default is 10. Controls retry attempts on transient network or rate-limit errors.
            max_wait=60          # Default is 60s. Maximum wait time between exponential backoff retries.
        )
        result = await aevaluate(
            dataset=evaluation_dataset,
            callbacks=CallbackManager(handlers=[]),  # Give Ragas its own trace root.
            metrics=[
                LLMContextRecall(),  # checks how much of the reference answer the chunks support.
                Faithfulness(),  # checks whether retrieved chunks support the answer's claims.
                AnswerCorrectness(),  # combines factual agreement and semantic similarity to the reference.
            ],
            llm=evaluator_llm,
            embeddings=LangchainEmbeddingsWrapper(get_embeddings()),
            raise_exceptions=False,  # Keep successful scores when a metric fails.
            show_progress=False,
            run_config=my_run_config,
        )

        feedback = [
            {"key": name, "score": float(value)}
            for name, value in result.scores[0].items()
            if value is not None and isfinite(value)
        ]
        return {"results": feedback}

    async def ainvoke(
        self,
        configurations: list[EvalConfig],
        models: list[str],
        max_concurrency: int | None = 1,
    ):
        """Run experiments in sequence, with max_concurrency rows in flight."""
        examples = await asyncio.to_thread(self.dataset_manager.get_examples)
        
        if not examples:
            dataset_name = self.dataset_manager.get_dataset_name()
            raise ValueError(f"LangSmith dataset {dataset_name} contains no examples.")

        results = []
        for model_name in models:
            model = get_llm(model_name)
            for config in configurations:
                async def target(inputs: dict) -> dict:
                    return await asyncio.to_thread(self.rag_target, inputs, config, model)

                prefix = f"{config.get_prefix()}-{model_name.replace('/','-')}"
                print(f"Running evaluation: {prefix}...")
                result = await self.client.aevaluate(
                    target,
                    data=examples,
                    evaluators=[self.evaluator_rag],
                    experiment_prefix=prefix,
                    max_concurrency=max_concurrency,
                )
                results.append(result)

        await asyncio.to_thread(self.client.flush)
        expected_feedback = [
            'feedback.context_recall',
            'feedback.faithfulness',
            'feedback.answer_correctness',
        ]
        for evaluation_result in results:
            runs = evaluation_result.to_pandas()
            counts = runs.reindex(columns=expected_feedback).count()
            coverage = ', '.join(
                f'{name.removeprefix("feedback.")}={count}/{len(examples)}'
                for name, count in counts.items()
            )
            print(f'{evaluation_result.experiment_name} | {coverage}')

        return results
