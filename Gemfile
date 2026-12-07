source "https://rubygems.org"

ruby "~> 3.4"

# RAG and agent: the Ruby implementation of LangChain. 0.19.5 is the latest release and a plain
# library; the main branch has since become a Rails engine.
gem "langchainrb", "~> 0.19.5"
# The OpenAI-compatible client langchainrb uses; it talks to LM Studio. langchainrb 0.19.5
# checks for this version range when it loads the client.
gem "ruby-openai", "~> 7.1.0"

# Training and running our own models in Ruby: torch-rb wraps LibTorch (0.27 needs LibTorch
# 2.15, see README), transformers-rb ports the BERT/MPNet/DeBERTa-v2 architectures onto it
gem "torch-rb", "~> 0.27.0"
gem "transformers-rb", "~> 0.2.0"
