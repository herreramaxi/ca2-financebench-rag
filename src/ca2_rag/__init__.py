def main() -> None:
    import argparse
    from pathlib import Path

    import gradio as gr

    from ca2_rag.agent.rag_agent import RagAgent
    from ca2_rag.llm import get_llm
    from ca2_rag.rag.rag_factory import RagFactory
    from ca2_rag.timed import timed

    dataset_version = "v10"  # Full dataset
    # dataset_version = "v11.2"  
    experiment_name = f"Final_{dataset_version}"
    experiments_root = Path(__file__).resolve().parents[2] / "notebooks" / "experiments"
    print("Loading indexes from experiment: ", experiment_name)
    
    parser = argparse.ArgumentParser(description="LADON: Financial Assistant Agent")
    parser.add_argument("--mode", choices=["terminal", "ui"], default="ui")
    parser.add_argument("--citation", action="store_true", help="Citation Enabled", default=False)
    parser.add_argument("--query_expansion", action="store_true", help="Query Expansion Enabled", default=False)
    args = parser.parse_args()

    model = get_llm("gpt-6-luna-low")
    rag_pipeline = RagFactory().build_optimized_rag(
        model=model,
        dataframe=None,
        citation_enabled=args.citation,
        experiment_name=experiment_name,
        experiments_root=str(experiments_root),
    )

    # model = get_llm("gpt-6.2-astra-max")
    agent = RagAgent(model=model, rag=rag_pipeline, use_query_expansion=args.query_expansion)
    if args.mode == "terminal":
        print("Launching Ladon in terminal mode. Type 'exit' to quit.")
        while True:
            question = input("👤 User: ")
            if question.lower() == "exit":
                break
            response = agent.invoke(question)
            print("🤖 Ladon: " + response.text)
    else:

        @timed
        def get_rag_response(message, history):
            print(len(history))
            print(history)
            response = agent.invoke(message)
            
            return response.text
        
        def on_clear():
            nonlocal agent
            agent = RagAgent(model=model, rag=rag_pipeline, use_query_expansion=args.query_expansion)
            print("Chat history cleared!")
    
    with gr.Blocks() as demo:
        chatbot = gr.Chatbot()
        chatbot.clear(fn=on_clear)

        gr.ChatInterface(
            fn=get_rag_response,
            chatbot=chatbot,
            title="LADON: Financial Assistant Agent",
        )

        # gr.ChatInterface(fn=get_rag_response, title="LADON: Financial Assistant Agent").launch()
    demo.launch()