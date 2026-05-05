from rag_query import ask_ai
import time

test_data = [
    {"q": "define airworthiness in aviation compliance", "expected": "airworthy"},
    {"q": "maintenance requirements under amc regulations", "expected": "maintenance"},
    {"q": "role of camo in airworthiness management", "expected": "camo"},
    {"q": "what is compliance monitoring system in aviation", "expected": "compliance"},
    {"q": "training requirements for aviation personnel", "expected": "training"},
]

correct = 0
total_time = 0

print("\n🚀 Starting Evaluation...\n")

for i, item in enumerate(test_data, 1):

    start = time.time()   # ⏱ start timer

    response = ask_ai(item["q"])

    end = time.time()     # ⏱ end timer

    response_time = end - start
    total_time += response_time

    keywords = item["expected"].split()
    is_correct = any(k in response for k in keywords)

    if is_correct:
        correct += 1

    print(f"Q{i}: {item['q']}")
    print(f"⏱ Time: {response_time:.2f} sec")
    print(f"Result: {'✅ Correct' if is_correct else '❌ Incorrect'}\n")

accuracy = correct / len(test_data)
avg_time = total_time / len(test_data)

print("📊 FINAL RESULT")
print("----------------------")
print(f"Accuracy: {accuracy * 100:.2f}%")
print(f"Average Response Time: {avg_time:.2f} sec")