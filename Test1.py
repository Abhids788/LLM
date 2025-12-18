import os

import pytest
from ragas import SingleTurnSample
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import LLMContextPrecisionWithoutReference
from langchain_openai import ChatOpenAI

@pytest.mark.asyncio
async def test_context_precision():
    # os.environ["OPENAI_API_KEY"] = ""
    llm= ChatOpenAI(model="gpt-4",temperature=0)
    langChain_llm= LangchainLLMWrapper(llm)

    context_precision= LLMContextPrecisionWithoutReference(llm=langChain_llm)


    # Feed Data
    sample= SingleTurnSample(
        user_input="How many articles are there in the Selenium webdriver python course?",
        response="There are 23 articles in the course.",
        retrieved_contexts=["Complete Understanding on Selenium Python API Methods with real time Scenarios on LIVE Websites\n\"Last but not least\" you can clear any Interview and can Lead Entire Selenium Python Projects from Design Stage\nThis course includes:\n17.5 hours on-demand video\nAssignments\n23 articles\n9 downloadable resources\nAccess on mobile and TV\nCertificate of completion\nRequirements",
                           "What you'll learn\nAt the end of this course, You will get complete knowledge on Python Automation using Selenium WebDriver\nYou will be able to implement Python Test Automation Frameworks from Scratch with all latest Technlogies\nComplete Understanding of Python Basics with many practise Examples to gain a solid exposure\nYou will be learning Python Unit Test Frameworks like PyTest which will helpful for Unit and Integration Testing"]
    )

    # score
    score = await context_precision.single_turn_ascore(sample)
    print(score)
    assert score >= .8


