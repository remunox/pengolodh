# Stage 0 check: langchainrb talks to LM Studio — chat, embeddings and an agent tool call.
#
# Run: bundle exec ruby spikes/llm_smoke.rb   (with LM Studio's server on localhost:1234)

require "langchain"

# langchainrb logs every raw API response at INFO
Langchain.logger.level = Logger::WARN

CHAT_MODEL = "mistralai/ministral-3-3b"
EMBEDDING_MODEL = "text-embedding-nomic-embed-text-v1.5"

# ruby-openai appends the API version ("v1/...") to uri_base itself
llm = Langchain::LLM::OpenAI.new(
  api_key: "lm-studio",
  llm_options: {uri_base: "http://localhost:1234/", request_timeout: 300},
  default_options: {
    chat_model: CHAT_MODEL,
    embedding_model: EMBEDDING_MODEL,
    # langchainrb knows the sizes of OpenAI's own embedding models only
    dimensions: 768,
    temperature: 0
  }
)

puts "== chat"
start = Time.now
reply = llm.chat(messages: [{role: "user", content: "Who is Glorfindel? One sentence."}])
puts reply.chat_completion, "(#{(Time.now - start).round} s)"

puts "\n== embeddings"
vector = llm.embed(text: "Glorfindel fought a Balrog at the fall of Gondolin.").embedding
puts "#{vector.size} numbers, first: #{vector.first(3).map { _1.round(4) }}"

puts "\n== agent with a tool"

class WordCounter
  extend Langchain::ToolDefinition

  define_function :count_words, description: "Count the words in a piece of text" do
    property :text, type: "string", description: "The text to count", required: true
  end

  def count_words(text:)
    tool_response(content: text.split.size.to_s)
  end
end

assistant = Langchain::Assistant.new(
  llm: llm,
  instructions: "You are a helpful assistant. Use your tools when they help.",
  tools: [WordCounter.new]
)
start = Time.now
assistant.add_message_and_run!(content: "How many words are in: 'Not all those who wander are lost'?")
assistant.messages.each do |m|
  calls = m.tool_calls.map { |c| c.dig("function", "name") + c.dig("function", "arguments") }
  puts "#{m.role.ljust(9)} #{m.content.to_s[0, 120]} #{calls.join(", ")}".rstrip
end
puts "(#{(Time.now - start).round} s)"
