"""
Prompt chaining example using the GenAI Framework.

This example demonstrates how to create complex multi-step workflows
using prompt chains for content generation and analysis.
"""

import os
import asyncio
from typing import Dict, Any, List
from src.llm import GPTClient, ClaudeClient
from src.prompt_engineering import PromptChain, PromptTemplate, PromptManager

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

def blog_post_chain_example(client):
    """Create a chain for generating blog posts."""
    print("📝 Blog Post Generation Chain")
    print("=" * 40)
    
    # Create the chain
    chain = PromptChain(
        name="blog_post_generator",
        description="Generate a complete blog post from a topic"
    )
    
    # Add steps to the chain
    chain.add_step(
        name="topic_research",
        prompt_template="""Research the following topic and provide key insights, facts, and interesting angles:

Topic: {topic}

Please provide:
1. Key facts and statistics
2. Current trends and developments
3. Different perspectives or viewpoints
4. Potential challenges or controversies
5. Future outlook

Research Output:""",
        output_key="research",
        description="Research the topic thoroughly"
    ).add_step(
        name="outline_creation",
        prompt_template="""Based on the following research, create a detailed outline for a blog post:

Research: {research}
Target Audience: {audience}
Blog Length: {length} words

Create an outline with:
1. Compelling headline
2. Introduction hook
3. Main sections (3-5 sections)
4. Key points for each section
5. Conclusion summary

Outline:""",
        output_key="outline",
        description="Create structured outline"
    ).add_step(
        name="introduction_writing",
        prompt_template="""Write an engaging introduction for this blog post:

Topic: {topic}
Outline: {outline}
Target Audience: {audience}

Write a compelling introduction that:
1. Hooks the reader immediately
2. Clearly states what the post is about
3. Explains why it matters to the reader
4. Sets up the main points to be covered

Introduction:""",
        output_key="introduction",
        description="Write compelling introduction"
    ).add_step(
        name="main_content",
        prompt_template="""Write the main content sections for this blog post:

Topic: {topic}
Outline: {outline}
Introduction: {introduction}
Target Audience: {audience}

Write detailed content for each main section in the outline. Make it:
1. Informative and valuable
2. Easy to read and engaging
3. Well-structured with clear headings
4. Include examples where relevant

Main Content:""",
        output_key="main_content",
        description="Write main content sections"
    ).add_step(
        name="conclusion_writing",
        prompt_template="""Write a strong conclusion for this blog post:

Topic: {topic}
Main Content: {main_content}

Write a conclusion that:
1. Summarizes the key points
2. Reinforces the main message
3. Provides actionable takeaways
4. Includes a call-to-action

Conclusion:""",
        output_key="conclusion",
        description="Write impactful conclusion"
    ).add_step(
        name="final_review",
        prompt_template="""Review and polish this complete blog post:

Introduction: {introduction}
Main Content: {main_content}
Conclusion: {conclusion}

Please review for:
1. Flow and coherence
2. Grammar and style
3. Readability
4. Overall impact

Provide the final polished version:

Final Blog Post:""",
        output_key="final_post",
        description="Review and polish final post"
    )
    
    # Execute the chain
    print("🔄 Executing blog post generation chain...")
    
    result = chain.execute(
        client,
        initial_context={
            "topic": "The Future of Remote Work",
            "audience": "Business professionals and managers",
            "length": "1200"
        }
    )
    
    # Display results
    print("\n📊 Chain Execution Summary:")
    summary = chain.get_execution_summary()
    for step, info in summary.items():
        print(f"  {step}: {info['status']} ({info['duration']:.2f}s)")
    
    print(f"\n✅ Final Blog Post:")
    print("=" * 50)
    print(result.get("final_post", "No final post generated"))
    
    return result

def content_analysis_chain_example(client):
    """Create a chain for analyzing content."""
    print("\n🔍 Content Analysis Chain")
    print("=" * 35)
    
    chain = PromptChain(
        name="content_analyzer",
        description="Analyze content for multiple dimensions"
    )
    
    # Add analysis steps
    chain.add_step(
        name="sentiment_analysis",
        prompt_template="""Analyze the sentiment of this content:

Content: {content}

Provide:
1. Overall sentiment (positive/negative/neutral)
2. Sentiment score (1-10)
3. Key emotional indicators
4. Tone analysis

Sentiment Analysis:""",
        output_key="sentiment",
        description="Analyze sentiment and tone"
    ).add_step(
        name="readability_analysis",
        prompt_template="""Analyze the readability and structure of this content:

Content: {content}

Evaluate:
1. Reading level and complexity
2. Sentence structure variety
3. Paragraph organization
4. Use of headings and formatting
5. Overall clarity

Readability Analysis:""",
        output_key="readability",
        description="Analyze readability"
    ).add_step(
        name="keyword_extraction",
        prompt_template="""Extract and analyze keywords from this content:

Content: {content}

Provide:
1. Primary keywords (5-10)
2. Secondary keywords (10-15)
3. Keyword density analysis
4. Topic clusters identified

Keyword Analysis:""",
        output_key="keywords",
        description="Extract keywords and topics"
    ).add_step(
        name="improvement_suggestions",
        prompt_template="""Based on the analysis, suggest improvements:

Content: {content}
Sentiment Analysis: {sentiment}
Readability Analysis: {readability}
Keyword Analysis: {keywords}

Provide specific suggestions for:
1. Content structure improvements
2. Engagement enhancements
3. SEO optimizations
4. Clarity improvements

Improvement Suggestions:""",
        output_key="suggestions",
        description="Generate improvement suggestions"
    )
    
    # Sample content to analyze
    sample_content = """
    Artificial Intelligence is revolutionizing the way we work and live. From smart home devices to advanced healthcare diagnostics, AI is becoming an integral part of our daily lives. However, with great power comes great responsibility. We must ensure that AI development is ethical, transparent, and beneficial for all humanity.
    
    The rapid advancement of machine learning algorithms has enabled computers to perform tasks that were once thought impossible. Natural language processing allows machines to understand and generate human language, while computer vision enables them to interpret visual information. These capabilities are transforming industries across the board.
    
    Despite the exciting possibilities, we face significant challenges. Privacy concerns, job displacement, and algorithmic bias are just a few of the issues that need careful consideration. As we move forward, it's crucial to develop AI systems that are not only powerful but also fair, accountable, and aligned with human values.
    """
    
    print("🔄 Executing content analysis chain...")
    
    result = chain.execute(
        client,
        initial_context={"content": sample_content}
    )
    
    # Display results
    print("\n📊 Analysis Results:")
    print("=" * 30)
    
    for key, value in result.items():
        if key != "content":  # Skip the original content
            print(f"\n{key.upper().replace('_', ' ')}:")
            print("-" * 20)
            print(value[:300] + "..." if len(value) > 300 else value)
    
    return result

def conditional_chain_example(client):
    """Create a chain with conditional steps."""
    print("\n🔀 Conditional Chain Example")
    print("=" * 35)
    
    chain = PromptChain(
        name="conditional_responder",
        description="Respond differently based on content type"
    )
    
    # Function to check if content is a question
    def is_question(context: Dict[str, Any]) -> bool:
        content = context.get("user_input", "")
        return content.strip().endswith("?") or any(
            content.lower().startswith(q) for q in ["what", "how", "why", "when", "where", "who"]
        )
    
    # Function to check if content needs creative response
    def needs_creativity(context: Dict[str, Any]) -> bool:
        content = context.get("user_input", "").lower()
        creative_keywords = ["story", "poem", "creative", "imagine", "write", "create"]
        return any(keyword in content for keyword in creative_keywords)
    
    # Add conditional steps
    chain.add_step(
        name="question_response",
        prompt_template="""The user asked a question: {user_input}

Provide a comprehensive, informative answer that:
1. Directly addresses the question
2. Provides clear explanations
3. Includes relevant examples
4. Suggests follow-up resources if applicable

Answer:""",
        output_key="response",
        condition=is_question,
        description="Handle questions"
    ).add_step(
        name="creative_response",
        prompt_template="""The user requested creative content: {user_input}

Create engaging, imaginative content that:
1. Fulfills their creative request
2. Is original and interesting
3. Uses vivid language and imagery
4. Captures the desired tone and style

Creative Response:""",
        output_key="response",
        condition=needs_creativity,
        description="Handle creative requests"
    ).add_step(
        name="general_response",
        prompt_template="""The user provided this input: {user_input}

Provide a helpful, relevant response that:
1. Acknowledges their input
2. Provides useful information or assistance
3. Is friendly and professional
4. Encourages further interaction

Response:""",
        output_key="response",
        description="Handle general inputs"
    )
    
    # Test different types of inputs
    test_inputs = [
        "What is machine learning and how does it work?",
        "Write a short story about a robot learning to paint",
        "I'm having trouble with my Python code"
    ]
    
    for user_input in test_inputs:
        print(f"\n👤 User Input: {user_input}")
        print("🤖 Processing...")
        
        result = chain.execute(
            client,
            initial_context={"user_input": user_input}
        )
        
        print(f"📝 Response: {result.get('response', 'No response generated')[:200]}...")
        
        # Show which step was executed
        summary = chain.get_execution_summary()
        executed_steps = [step for step, info in summary.items() if info['status'] == 'completed']
        print(f"🔧 Executed step: {executed_steps[-1] if executed_steps else 'None'}")
        
        chain.reset()  # Reset for next input

async def async_chain_example(client):
    """Demonstrate async chain execution."""
    print("\n⚡ Async Chain Example")
    print("=" * 30)
    
    chain = PromptChain(
        name="parallel_analyzer",
        description="Analyze multiple aspects in parallel"
    )
    
    # Add steps that could be run in parallel
    chain.add_step(
        name="topic_extraction",
        prompt_template="Extract the main topics from: {text}\n\nTopics:",
        output_key="topics"
    ).add_step(
        name="summary_generation",
        prompt_template="Summarize this text in 2 sentences: {text}\n\nSummary:",
        output_key="summary"
    ).add_step(
        name="key_insights",
        prompt_template="What are the key insights from: {text}\n\nInsights:",
        output_key="insights"
    )
    
    sample_text = """
    The rise of artificial intelligence has transformed numerous industries, from healthcare to finance. Machine learning algorithms can now diagnose diseases, predict market trends, and even create art. However, this technological revolution also brings challenges such as job displacement and ethical concerns about privacy and bias in AI systems.
    """
    
    print("🔄 Executing async chain...")
    
    result = await chain.aexecute(
        client,
        initial_context={"text": sample_text}
    )
    
    print("\n📊 Async Results:")
    for key, value in result.items():
        if key != "text":
            print(f"{key}: {value}")

def main():
    """Main function to run chain examples."""
    print("GenAI Framework - Prompt Chaining Examples")
    print("=========================================")
    
    # Check for API keys
    if not os.getenv('OPENAI_API_KEY') and not os.getenv('ANTHROPIC_API_KEY'):
        print("❌ No API keys found in environment variables.")
        print("Please set OPENAI_API_KEY and/or ANTHROPIC_API_KEY")
        return
    
    try:
        client = setup_client()
        print(f"✅ Connected to {client.__class__.__name__}")
    except Exception as e:
        print(f"❌ Error setting up client: {e}")
        return
    
    print("\nChoose an example:")
    print("1. Blog Post Generation Chain")
    print("2. Content Analysis Chain")
    print("3. Conditional Chain")
    print("4. Async Chain")
    print("5. Run All Examples")
    
    choice = input("\nEnter choice (1-5): ").strip()
    
    try:
        if choice == "1":
            blog_post_chain_example(client)
        elif choice == "2":
            content_analysis_chain_example(client)
        elif choice == "3":
            conditional_chain_example(client)
        elif choice == "4":
            asyncio.run(async_chain_example(client))
        elif choice == "5":
            blog_post_chain_example(client)
            content_analysis_chain_example(client)
            conditional_chain_example(client)
            asyncio.run(async_chain_example(client))
        else:
            print("Invalid choice. Running blog post example...")
            blog_post_chain_example(client)
            
    except Exception as e:
        print(f"❌ Error running example: {e}")
    
    print("\n✅ Examples completed!")

if __name__ == "__main__":
    main()
