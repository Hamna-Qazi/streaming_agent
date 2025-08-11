import os 
import asyncio
import random
from dotenv import load_dotenv
from agents import Agent, ItemHelpers, Runner, function_tool, AsyncOpenAI, OpenAIChatCompletionsModel
from agents.run import RunConfig

load_dotenv()#This loads the variables from .env into os.environ

# Get the Gemini API key from environment variables
gemini_api_key=os.getenv("GEMINI_API_KEY")

# Raise error if the Gemini API key is missing
if not gemini_api_key:
    raise ValueError("GEMINI_API_KEY is not set. Please ensure it is defined in your .env file.")

# Create an external OpenAI client to connect to Gemini API
external_client=AsyncOpenAI(
    api_key=gemini_api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)

# Define the chat completion model using Gemini
model=OpenAIChatCompletionsModel(
    model="gemini-2.0-flash",
    openai_client=external_client
)
# Configuration for running the agent
config=RunConfig(
    model=model,
    model_provider=external_client,
    tracing_disabled=True #Disable tracing for cleaner logs
)

# Define a tool that randomly decides how many jokes to tell
@function_tool
def how_many_jokes()-> int:
     # Return a random number between 1 and 10
    return random.randint(1, 10)
# Main async function to run the agent and process streamed events

async def main():
     # Initialize the agent with name, instructions, and tools
    agents = Agent(
    name="Joker",
    instructions=(
        "Use the `how_many_jokes` tool to decide how many jokes to tell,"
        "then tell that many jokes about technology and AI."
    ),
    tools=[how_many_jokes]
)
    
    # Run the agent in streaming mode, passing the input prompt and config
    result =Runner.run_streamed(
        agents,
        input="Hello",# Initial prompt to the agent
        run_config=config
    )

    print("=== Run starting ===")

    # Process streamed events asynchronously as they arrive
    async for event in result.stream_events():
     # Skip raw response events to reduce noise in output
     if event.type =="raw_response_event":
        continue

     # Print when the agent's internal state updates
     elif event.type =="agent_updated_stream_event":
        print(f"Agent updated: {event.new_agent.name}")
        continue

     # Handle streaming events related to tool calls and message outputs
     elif event.type =="run_item_stream_event":
        if event.item.type == "tool_call_item":
           print("--Tool was called")
        elif event.item.type =="tool_call_output_item":
           print(f"-- Tool output: {event.item.output}")    
        elif event.item.type == "message_output_item":
                print(f"-- Message output:\n{ItemHelpers.text_message_output(event.item)}")
        else:
                # Ignore any other item events
                pass      
        
        # Run the async main function safely, catching exceptions silently
try:
    asyncio.run(main())
except Exception as e:
    print(f"Error during execution: {e}")

print("=== Run complete ===")

