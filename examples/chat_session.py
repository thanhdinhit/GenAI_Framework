"""
Chat session example using the GenAI Framework.

This example demonstrates how to create an interactive chat session
with conversation history and context management.
"""

import os
import asyncio
from typing import List, Dict, Any
from datetime import datetime
from src.llm import GPTClient, ClaudeClient, LLMMessage
from src.utils import Cache

class ChatSession:
    """Interactive chat session with history management."""
    
    def __init__(self, client, system_message: str = None, max_history: int = 20):
        """
        Initialize chat session.
        
        Args:
            client: LLM client (GPT or Claude)
            system_message: Initial system message
            max_history: Maximum number of messages to keep in history
        """
        self.client = client
        self.max_history = max_history
        self.messages: List[LLMMessage] = []
        self.session_start = datetime.now()
        
        # Add system message if provided
        if system_message:
            self.messages.append(
                LLMMessage(role="system", content=system_message)
            )
    
    def add_user_message(self, content: str):
        """Add a user message to the conversation."""
        self.messages.append(
            LLMMessage(role="user", content=content)
        )
        self._trim_history()
    
    def add_assistant_message(self, content: str):
        """Add an assistant message to the conversation."""
        self.messages.append(
            LLMMessage(role="assistant", content=content)
        )
        self._trim_history()
    
    def _trim_history(self):
        """Keep conversation history within max_history limit."""
        if len(self.messages) > self.max_history:
            # Keep system message (if exists) and recent messages
            system_messages = [msg for msg in self.messages if msg.role == "system"]
            other_messages = [msg for msg in self.messages if msg.role != "system"]
            
            # Keep most recent messages
            recent_messages = other_messages[-(self.max_history - len(system_messages)):]
            
            self.messages = system_messages + recent_messages
    
    def get_response(self) -> str:
        """Get response from the LLM."""
        try:
            response = self.client.chat(self.messages)
            self.add_assistant_message(response.content)
            return response.content
        except Exception as e:
            error_msg = f"Error getting response: {e}"
            print(f"❌ {error_msg}")
            return error_msg
    
    async def get_response_async(self) -> str:
        """Get response from the LLM asynchronously."""
        try:
            response = await self.client.achat(self.messages)
            self.add_assistant_message(response.content)
            return response.content
        except Exception as e:
            error_msg = f"Error getting response: {e}"
            print(f"❌ {error_msg}")
            return error_msg
    
    def get_conversation_summary(self) -> Dict[str, Any]:
        """Get summary of the conversation."""
        user_messages = len([m for m in self.messages if m.role == "user"])
        assistant_messages = len([m for m in self.messages if m.role == "assistant"])
        
        return {
            "session_duration": str(datetime.now() - self.session_start),
            "total_messages": len(self.messages),
            "user_messages": user_messages,
            "assistant_messages": assistant_messages,
            "model": getattr(self.client, 'model', 'unknown')
        }
    
    def export_conversation(self, filename: str = None) -> str:
        """Export conversation to a text file."""
        if not filename:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"chat_session_{timestamp}.txt"
        
        with open(filename, 'w', encoding='utf-8') as f:
            f.write(f"Chat Session Export\n")
            f.write(f"Generated: {datetime.now()}\n")
            f.write(f"Model: {getattr(self.client, 'model', 'unknown')}\n")
            f.write("=" * 50 + "\n\n")
            
            for i, message in enumerate(self.messages, 1):
                f.write(f"{i}. {message.role.upper()}: {message.content}\n\n")
        
        return filename

def setup_client():
    """Set up an LLM client."""
    openai_key = os.getenv('OPENAI_API_KEY')
    anthropic_key = os.getenv('ANTHROPIC_API_KEY')
    
    if openai_key:
        return GPTClient(api_key=openai_key, model="gpt-4", temperature=0.7)
    elif anthropic_key:
        return ClaudeClient(api_key=anthropic_key, temperature=0.7)
    else:
        raise ValueError("No API keys found. Set OPENAI_API_KEY or ANTHROPIC_API_KEY")

def interactive_chat():
    """Run an interactive chat session."""
    print("🤖 GenAI Framework - Interactive Chat Session")
    print("=" * 50)
    
    try:
        client = setup_client()
        print(f"✅ Connected to {client.__class__.__name__}")
    except Exception as e:
        print(f"❌ Error setting up client: {e}")
        return
    
    # Set up system message
    system_message = """You are a helpful AI assistant. You are knowledgeable, friendly, and concise in your responses. You can help with various topics including programming, science, literature, and general questions."""
    
    # Create chat session
    session = ChatSession(client, system_message=system_message)
    
    print("\n💬 Chat session started!")
    print("Type 'quit', 'exit', or 'bye' to end the session")
    print("Type 'summary' to see conversation statistics")
    print("Type 'export' to save the conversation")
    print("-" * 50)
    
    while True:
        try:
            # Get user input
            user_input = input("\n👤 You: ").strip()
            
            if not user_input:
                continue
            
            # Check for special commands
            if user_input.lower() in ['quit', 'exit', 'bye']:
                print("\n👋 Goodbye! Chat session ended.")
                break
            
            elif user_input.lower() == 'summary':
                summary = session.get_conversation_summary()
                print("\n📊 Conversation Summary:")
                for key, value in summary.items():
                    print(f"   {key.replace('_', ' ').title()}: {value}")
                continue
            
            elif user_input.lower() == 'export':
                filename = session.export_conversation()
                print(f"\n💾 Conversation exported to: {filename}")
                continue
            
            # Add user message and get response
            session.add_user_message(user_input)
            
            print("\n🤖 Assistant: ", end="", flush=True)
            response = session.get_response()
            print(response)
            
        except KeyboardInterrupt:
            print("\n\n⏹️ Chat interrupted by user.")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}")
            break
    
    # Show final summary
    summary = session.get_conversation_summary()
    print(f"\n📈 Final session stats:")
    print(f"   Duration: {summary['session_duration']}")
    print(f"   Total exchanges: {summary['user_messages']}")

async def async_chat_demo():
    """Demonstrate async chat capabilities."""
    print("\n🚀 Async Chat Demo")
    print("=" * 30)
    
    try:
        client = setup_client()
    except Exception as e:
        print(f"❌ Error setting up client: {e}")
        return
    
    session = ChatSession(
        client,
        system_message="You are a creative writing assistant. Help users write stories, poems, and creative content.",
        max_history=10
    )
    
    prompts = [
        "Write a haiku about programming",
        "Create a short story opening about a mysterious door",
        "Write a poem about artificial intelligence"
    ]
    
    for prompt in prompts:
        print(f"\n👤 User: {prompt}")
        session.add_user_message(prompt)
        
        print("🤖 Assistant: ", end="", flush=True)
        response = await session.get_response_async()
        print(response)

def cached_chat_demo():
    """Demonstrate chat with caching."""
    print("\n💾 Cached Chat Demo")
    print("=" * 25)
    
    try:
        client = setup_client()
        cache = Cache(cache_type="memory", ttl=300)  # 5 minute cache
    except Exception as e:
        print(f"❌ Error setting up: {e}")
        return
    
    class CachedChatSession(ChatSession):
        def __init__(self, client, cache, **kwargs):
            super().__init__(client, **kwargs)
            self.cache = cache
        
        def get_response(self) -> str:
            # Create cache key from recent messages
            recent_messages = self.messages[-3:]  # Last 3 messages
            cache_key = self.cache.create_key(
                "chat_response",
                str([m.content for m in recent_messages])
            )
            
            # Check cache first
            cached_response = self.cache.get(cache_key)
            if cached_response:
                print(" [CACHED]", end="")
                self.add_assistant_message(cached_response)
                return cached_response
            
            # Get new response and cache it
            response = super().get_response()
            if not response.startswith("Error"):
                self.cache.set(cache_key, response)
            
            return response
    
    session = CachedChatSession(
        client,
        cache,
        system_message="You are a helpful assistant."
    )
    
    # Test with repeated questions
    test_questions = [
        "What is Python?",
        "Explain machine learning",
        "What is Python?",  # This should be cached
        "What are the benefits of AI?"
    ]
    
    for question in test_questions:
        print(f"\n👤 User: {question}")
        session.add_user_message(question)
        
        print("🤖 Assistant:", end="")
        response = session.get_response()
        print(f" {response[:100]}...")

def main():
    """Main function to run chat examples."""
    print("GenAI Framework - Chat Session Examples")
    print("======================================")
    
    # Check for API keys
    if not os.getenv('OPENAI_API_KEY') and not os.getenv('ANTHROPIC_API_KEY'):
        print("❌ No API keys found in environment variables.")
        print("Please set OPENAI_API_KEY and/or ANTHROPIC_API_KEY")
        return
    
    print("\nChoose an example:")
    print("1. Interactive Chat")
    print("2. Async Chat Demo") 
    print("3. Cached Chat Demo")
    print("4. Run All Demos")
    
    choice = input("\nEnter choice (1-4): ").strip()
    
    try:
        if choice == "1":
            interactive_chat()
        elif choice == "2":
            asyncio.run(async_chat_demo())
        elif choice == "3":
            cached_chat_demo()
        elif choice == "4":
            cached_chat_demo()
            asyncio.run(async_chat_demo())
            print("\n" + "="*50)
            interactive_chat()
        else:
            print("Invalid choice. Running interactive chat...")
            interactive_chat()
            
    except Exception as e:
        print(f"❌ Error running example: {e}")

if __name__ == "__main__":
    main()
