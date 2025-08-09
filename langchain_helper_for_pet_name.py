from langchain_openai import OpenAI
from dotenv import load_dotenv
from langchain.prompts import PromptTemplate
from langchain_community.agent_toolkits.load_tools import load_tools
from langchain.agents import initialize_agent
from langchain.agents import AgentType
load_dotenv()

def generate_pet_name(animal_type, pet_colour):
    llm = OpenAI(temperature=0.7)
    prompt_template_name = PromptTemplate(
        input_variables = ['animal_type','pet_color'],
        template =  "I have a {animal_type} pet and I want a cool name for it.it is {pet_color} in color. Suggest me five cool names for my pet"
    )
    # prompt = "I have a dog pet and I want a cool name for it. Suggest me five cool names for my pet"

    # name = llm.invoke(prompt)
    # 
    chain = prompt_template_name | llm  # New RunnableSequence pattern
    response = chain.invoke({'animal_type': animal_type, 'pet_color':pet_colour})
    return response

def langchain_agent():
    llm = OpenAI(temperature=0.5)

    tools = load_tools(["wikipedia"], llm = llm)

    agent = initialize_agent(
        tools, llm, agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION, verbose= True
    )
    
    result = agent.invoke(
    {"input": "What is the average age of a dog in years?only give the average age number as output"}
    )
    print(result['output'])


if __name__ == "__main__":
    #print(generate_pet_name("cow","black")) 
    langchain_agent()