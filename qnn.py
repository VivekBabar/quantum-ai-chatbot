
#pip install -U transformers accelerate bitsandbytes qiskit qiskit-machine-learning
# ==============================
# 🔥 IMPORTS
# ==============================
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
import torch
import numpy as np

# ==============================
# ⚛️ QNN SETUP
# ==============================
from qiskit.circuit.library import ZZFeatureMap, RealAmplitudes
from qiskit_machine_learning.neural_networks import EstimatorQNN

feature_map = ZZFeatureMap(2)
ansatz = RealAmplitudes(2)

qnn = EstimatorQNN(
    circuit=feature_map.compose(ansatz),
    input_params=feature_map.parameters,
    weight_params=ansatz.parameters
)

def process_with_qnn(text):
    value = sum(ord(c) for c in text) % 10
    input_data = np.array([value, value])
    weights = np.random.rand(qnn.num_weights)
    result = qnn.forward(input_data, weights)
    return float(result[0])

print("⚛️ QNN Ready")


# ==============================
# 🤖 LOAD MISTRAL MODEL
# ==============================
model_name = "mistralai/Mistral-7B-Instruct-v0.1"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4"
)

tokenizer = AutoTokenizer.from_pretrained(model_name)

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    quantization_config=bnb_config,
    device_map="auto"
)

print("✅ Mistral Model Loaded")


# ==============================
# 🧠 CHAT MEMORY
# ==============================
chat_history = []

def build_prompt(user_input):
    global chat_history

    chat_history.append(f"User: {user_input}")

    # Keep last 5 exchanges
    history = "\n".join(chat_history[-5:])

    prompt = f"<s>[INST] {history} [/INST]"
    return prompt


# ==============================
# 💬 CHATBOT FUNCTION
# ==============================
def chatbot(user_input):
    global chat_history

    prompt = build_prompt(user_input)

    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

    outputs = model.generate(
        **inputs,
        max_new_tokens=150,
        temperature=0.7,
        do_sample=True
    )

    response = tokenizer.decode(outputs[0], skip_special_tokens=True)

    # Clean output
    response = response.split("[/INST]")[-1].strip()

    # Save bot response
    chat_history.append(f"Bot: {response}")

    # QNN signal
    qnn_signal = process_with_qnn(user_input)

    return f"{response} ⚛️ QNN:{round(qnn_signal,3)}"


# ==============================
# 🔄 MEMORY CONTROL
# ==============================
def clear_memory():
    global chat_history
    chat_history = []
    print("🧠 Memory cleared!")


# ==============================
# ▶️ RUN CHATBOT
# ==============================
print("\n🚀 Chatbot Ready! Type 'exit' to stop, 'clear' to reset memory.\n")

while True:
    user_input = input("You: ")

    if user_input.lower() == "exit":
        print("👋 Goodbye!")
        break

    if user_input.lower() == "clear":
        clear_memory()
        continue

    reply = chatbot(user_input)
    print("Bot:", reply)