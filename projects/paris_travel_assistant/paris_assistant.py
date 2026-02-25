import os
from openai import OpenAI

# Define the model to use
model = "gpt-4o-mini"

# Define the client
client = OpenAI()

# Add in conversational code
conversation = [ {"role": "system", "content": "You are a Parisian expert, delivering valuable insights into the city's iconic landmarks and hidden treasures. You will respond intelligently and provide a more engaging and immersive travel planning experience for the clientele of Peterman Reality Tours. Make sure to be user-friendly and gentle when answering. You will use a temperature of 0.0 and a maximum number of tokens of 100"}]

user_q = ["How far away is the Louvre from the Eiffel Tower (in miles) if you are driving?", "Where is the Arc de Triomphe?", "What are the must-see artworks at the Louvre Musuem?"]

for q in user_q:
    user_dict = {"role": "user", "content": q}
    conversation.append(user_dict)

    response = client.chat.completions.create(
        model=model,
        messages=conversation
    )

    assistant_dict = {"role": "assistant", "content": response.choices[0].message.content}
    conversation.append(assistant_dict)

