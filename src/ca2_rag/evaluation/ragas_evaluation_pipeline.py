from dataclasses import dataclass
import json
from pathlib import Path
from langchain_openai import OpenAIEmbeddings
from langsmith import Client
from langchain.chat_models import BaseChatModel
from ragas import EvaluationDataset, RunConfig, evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.metrics import (
    LLMContextRecall,
    LLMContextPrecisionWithReference,
    Faithfulness,
    FactualCorrectness,
    AnswerCorrectness,
    ResponseRelevancy
)
from ragas.llms import LangchainLLMWrapper
from math import isfinite
from pydantic import BaseModel, Field    
from langchain_core.callbacks import CallbackManager
from tqdm import tqdm
from ca2_rag.evaluation.langsmith_dataset_manager import LangSmithDatasetManager
from ca2_rag.evaluation.shared import EvalConfig
from ca2_rag.llm import get_llm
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
    
    def rag_target(self, inputs: dict, config: EvalConfig) -> dict:
        response, retrieved_docs = config.generation_pipeline.invoke(inputs["question"], config.k_results)
        page_contents =[ doc.page_content for doc in retrieved_docs]
        
        return {
            "response": response.text,
            "retrieved_contexts" : page_contents
        }

    def evaluator_rag(self, inputs: dict, outputs: dict, reference_outputs: dict, evaluation_model: BaseChatModel) -> dict:
        evaluation_dataset = EvaluationDataset.from_list([
            {
                "user_input": inputs["question"],
                "retrieved_contexts": outputs["retrieved_contexts"],
                "response": outputs["response"],
                "reference": reference_outputs["reference"]
            }  
        ])
        
        evaluator_llm = LangchainLLMWrapper(
            evaluation_model,
            bypass_n=True,
            bypass_temperature=True,
        )

        my_run_config = RunConfig(
            max_workers=4,       # Score one metric at a time.
            timeout=120,         # Default is 180s. Lowering this prevents hung requests from stalling a run.
            max_retries=3,       # Default is 10. Controls retry attempts on transient network or rate-limit errors.
            max_wait=60          # Default is 60s. Maximum wait time between exponential backoff retries.
        )
        result = evaluate(
            dataset = evaluation_dataset,
            callbacks=CallbackManager(handlers=[]),  # Give Ragas its own trace root.
            metrics=[
                #Retrieval Metrics
                LLMContextRecall(),  # checks how much of the reference answer the chunks support.
                # LLMContextPrecisionWithReference(),  # rewards ranking useful chunks higher.
                
                # Generation Metrics
                Faithfulness(),  # checks whether retrieved chunks support the answer's claims.
                # FactualCorrectness(),  # compares factual claims with the reference answer.
                AnswerCorrectness(),  # combines factual agreement and semantic similarity to the reference.
                # ResponseRelevancy(),  # checks how directly the answer addresses the question.
            ],
            llm=evaluator_llm,
            embeddings=LangchainEmbeddingsWrapper(OpenAIEmbeddings(model="text-embedding-3-large")),
            raise_exceptions=False,  # Keep successful scores when a metric fails.
            show_progress=True,
            run_config=my_run_config,
            # allow_nest_asyncio=False,
        )

        feedback = [
            {"key": name, "score": float(value)}
            for name, value in result.scores[0].items()
            if value is not None and isfinite(value)
        ]
        return {"results": feedback}

    def invoke(self, configurations: list[EvalConfig], max_concurrency: int | None = 0):      
        examples = self.dataset_manager.get_examples()
        
        if not examples:
            dataset_name = self.dataset_manager.get_dataset_name()
            raise ValueError(f"LangSmith dataset {dataset_name} contains no examples.")

        def start_experiment(config: EvalConfig):
            def target(inputs: dict) -> dict:
                return self.rag_target(inputs, config)

            print(f"Running evaluation: {config}...")
            
            return self.client.evaluate(
                target,
                data=examples,
                evaluators=[lambda inputs, outputs, reference_outputs : self.evaluator_rag(inputs, outputs,reference_outputs, self.evaluation_model)],
                experiment_prefix=config.get_prefix(),
                max_concurrency=max_concurrency,
                blocking=False,
            )

        results = [start_experiment(config) for config in configurations]
        for result in results:
            result.wait()
        self.client.flush()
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
       
    def execute_rag_and_save_results(self, configurations: list[EvalConfig]):
        folder_path = create_experiments_folder_for(self.experiment_name, self.experiments_folder)      
        out_path = folder_path / self.rag_predictions_file  
        
        if not out_path.exists() or self.override_predictions:  
            print(f"Predictions not found on {out_path}")  
            print("Generating RAG Predictions...")
            examples = self.dataset_manager.get_examples()
        
            count = 0
            with out_path.open("w", encoding="utf-8") as f:
                for config in tqdm(configurations):
                    for example in examples:
                        output = self.rag_target(example.inputs, config)
                        row = {
                            "example_id": str(example.id),
                            "run": config.get_prefix(),
                            "k": config.k_results,
                            "question": example.inputs["question"],
                            "reference": example.outputs["reference"],
                            "response": output["response"],
                            "retrieved_contexts": output["retrieved_contexts"],
                        }
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                        f.flush()
                        count += 1
                        print(f"{count:02d} {row['run']} | {row['question'][:70]}")

            print(f"saved {count} rows to {out_path}")

        print(f"Loading RAG predictions from {out_path}...")
        rows = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines()]
        return rows
