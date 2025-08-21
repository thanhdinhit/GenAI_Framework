"""
Basic completion example using the GenAI Framework.

This example demonstrates how to use the GPT and Claude clients
for simple text completion tasks.
"""

import os
import asyncio
from src.llm import GPTClient, ClaudeClient, LLMMessage

def setup_clients():
    """Set up LLM clients with API keys from environment variables."""
    openai_key = os.getenv('OPENAI_API_KEY')
    anthropic_key = os.getenv('ANTHROPIC_API_KEY')
    
    clients = {}
    
    if openai_key:
        clients['gpt'] = GPTClient(
            api_key=openai_key,
            model="gpt-4",
            temperature=0.7,
            max_tokens=1000
        )
        print("✅ GPT client initialized")
    else:
        print("⚠️ OPENAI_API_KEY not found in environment")
    
    if anthropic_key:
        clients['claude'] = ClaudeClient(
            api_key=anthropic_key,
            model="claude-3-sonnet-20240229",
            temperature=0.7,
            max_tokens=1000
        )
        print("✅ Claude client initialized")
    else:
        print("⚠️ ANTHROPIC_API_KEY not found in environment")
    
    return clients

def basic_completion_example(clients):
    """Demonstrate basic text completion."""
    print("\n" + "="*50)
    print("BASIC COMPLETION EXAMPLE")
    print("="*50)
    
    prompt = "Explain the concept of machine learning in simple terms."
    
    for name, client in clients.items():
        print(f"\n{name.upper()} Response:")
        print("-" * 20)
        
        try:
            response = client.complete(prompt)
            print(response.content)
            
            if response.usage:
                print(f"\nTokens used: {response.usage}")
            
            print(f"Model: {response.model}")
            
        except Exception as e:
            print(f"Error with {name}: {e}")

def chat_example(clients):
    """Demonstrate chat interface."""
    print("\n" + "="*50)
    print("CHAT EXAMPLE")
    print("="*50)
    
    messages = [
        LLMMessage(role="system", content="You are a helpful AI assistant specializing in technology."),
        LLMMessage(role="user", content="What are the main differences between AI, ML, and Deep Learning?"),
    ]
    
    for name, client in clients.items():
        print(f"\n{name.upper()} Chat Response:")
        print("-" * 25)
        
        try:
            response = client.chat(messages)
            print(response.content)
            
            if response.usage:
                print(f"\nTokens used: {response.usage}")
                
        except Exception as e:
            print(f"Error with {name}: {e}")

def token_counting_example(clients):
    """Demonstrate token counting functionality."""
    print("\n" + "="*50)
    print("TOKEN COUNTING EXAMPLE")
    print("="*50)
    
    test_text = "This is a sample text to count tokens for demonstration purposes."
    
    for name, client in clients.items():
        print(f"\n{name.upper()} Token Count:")
        print("-" * 22)
        
        try:
            token_count = client.count_tokens(test_text)
            print(f"Text: '{test_text}'")
            print(f"Token count: {token_count}")
            
            # Get model info
            model_info = client.get_model_info()
            print(f"Model info: {model_info}")
            
        except Exception as e:
            print(f"Error with {name}: {e}")

async def streaming_example(clients):
    """Demonstrate streaming responses."""
    print("\n" + "="*50)
    print("STREAMING EXAMPLE")
    print("="*50)
    
    prompt = "Write a short story about a robot learning to paint."
    
    for name, client in clients.items():
        print(f"\n{name.upper()} Streaming Response:")
        print("-" * 27)
        
        try:
            print("Story: ", end="", flush=True)
            async for chunk in client.stream_complete(prompt):
                print(chunk, end="", flush=True)
            print("\n")
            
        except Exception as e:
            print(f"Error with {name}: {e}")

def compare_models(clients):
    """Compare responses from different models."""
    print("\n" + "="*50)
    print("MODEL COMPARISON")
    print("="*50)
    
    prompt = "What are the benefits and risks of artificial intelligence?"
    
    responses = {}
    
    # Collect responses
    for name, client in clients.items():
        try:
            response = client.complete(prompt)
            responses[name] = {
                'content': response.content,
                'usage': response.usage,
                'model': response.model
            }
        except Exception as e:
            responses[name] = {'error': str(e)}
    
    # Display comparison
    print(f"Prompt: {prompt}\n")
    
    for name, response_data in responses.items():
        print(f"{name.upper()}:")
        print("-" * (len(name) + 1))
        
        if 'error' in response_data:
            print(f"❌ Error: {response_data['error']}")
        else:
            print(f"Model: {response_data['model']}")
            if response_data['usage']:
                print(f"Tokens: {response_data['usage']}")
            print(f"Response: {response_data['content'][:200]}...")
        
        print()

def main():
    """Main function to run all examples."""
    print("GenAI Framework - Basic Completion Examples")
    print("==========================================")
    
    # Check for API keys
    if not os.getenv('OPENAI_API_KEY') and not os.getenv('ANTHROPIC_API_KEY'):
        print("❌ No API keys found in environment variables.")
        print("Please set OPENAI_API_KEY and/or ANTHROPIC_API_KEY")
        return
    
    # Set up clients
    clients = setup_clients()
    
    if not clients:
        print("❌ No clients could be initialized.")
        return
    
    # Run examples
    try:
        basic_completion_example(clients)
        chat_example(clients)
        token_counting_example(clients)
        compare_models(clients)
        
        # Run async streaming example
        print("\nRunning streaming example...")
        asyncio.run(streaming_example(clients))
        
    except KeyboardInterrupt:
        print("\n\n⏹️ Examples interrupted by user.")
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
    
    print("\n✅ Examples completed!")

if __name__ == "__main__":
    main()
