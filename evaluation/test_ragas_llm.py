
from evaluation.ragas_config import get_evaluator_llm


def main():
    print("[TEST] Connecting RAGAS to Ollama...")

    llm = get_evaluator_llm()

    print("[SUCCESS] RAGAS LLM initialized!")
    print(f"Model: {llm.model}")


if __name__ == "__main__":
    main()
