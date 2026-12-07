# Stage 0 check: fine-tuning a transformer in pure Ruby — gradients flow, the loss falls,
# and the weights survive saving and loading. A tiny BERT on a handful of
# evidence/claim pairs: it only proves the machinery works, it learns nothing useful.
#
# Run: bundle exec ruby spikes/finetune_smoke.rb

require "torch"
require "transformers"

MODEL = "google/bert_uncased_L-2_H-128_A-2" # 2 layers, 17 MB
LABELS = %w[supported contradicted unrelated].freeze
WEIGHTS = File.expand_path("../tmp/finetune_smoke.pth", __dir__)

# [evidence, claim, label]
PAIRS = [
  ["Glorfindel fought a Balrog at the fall of Gondolin.", "Glorfindel fought a Balrog.", 0],
  ["Glorfindel fought a Balrog at the fall of Gondolin.", "Glorfindel never fought a Balrog.", 1],
  ["Glorfindel fought a Balrog at the fall of Gondolin.", "Bilbo lived in Hobbiton.", 2],
  ["Watson was struck on the shoulder by a Jezail bullet.", "Watson was wounded in the shoulder.", 0],
  ["Watson was struck on the shoulder by a Jezail bullet.", "Watson was wounded in the leg.", 1],
  ["Watson was struck on the shoulder by a Jezail bullet.", "Holmes played the violin.", 2]
].freeze

# transformers-rb 0.2.0 infers the loss by comparing the labels' dtype (:int64) with Torch.long,
# which returns the alias :long, so it never matches and falls back to the multi-label loss.
# Stating the problem type avoids the check.
MODEL_OPTIONS = {num_labels: LABELS.size, problem_type: "single_label_classification"}.freeze

Torch.manual_seed(42)
tokenizer = Transformers::AutoTokenizer.from_pretrained(MODEL)
model = Transformers::AutoModelForSequenceClassification.from_pretrained(MODEL, **MODEL_OPTIONS)

batch = tokenizer.(PAIRS.map(&:first), text_pair: PAIRS.map { _1[1] }, padding: true, return_tensors: "pt")
labels = Torch.tensor(PAIRS.map(&:last))

def predictions(model, batch)
  model.eval
  Torch.no_grad { model.(**batch)[:logits].argmax(1).to_a }
end

optimizer = Torch::Optim::AdamW.new(model.parameters, lr: 1e-3)
model.train
30.times do |step|
  optimizer.zero_grad
  loss = model.(**batch, labels: labels)[:loss]
  loss.backward
  optimizer.step
  puts format("step %2d  loss %.4f", step + 1, loss.item) if (step % 5).zero? || step == 29
end

trained = predictions(model, batch)
puts "\nlabels:      #{labels.to_a}", "predictions: #{trained}"

Dir.mkdir(File.dirname(WEIGHTS)) unless Dir.exist?(File.dirname(WEIGHTS))
Torch.save(model.state_dict, WEIGHTS)
reloaded = Transformers::AutoModelForSequenceClassification.from_pretrained(MODEL, **MODEL_OPTIONS)
# torch-rb's state_dict leaves out non-persistent buffers (here position_ids/token_type_ids,
# constant index tables rather than learned weights), but load_state_dict demands them and has
# no strict: false yet, so they are taken from the fresh model; the prediction check below
# catches any learned weight that didn't load
state = Torch.load(WEIGHTS)
# (unlike PyTorch, named_buffers doesn't recurse into submodules by default)
reloaded.named_buffers(recurse: true).each { |name, buffer| state[name] ||= buffer }
reloaded.load_state_dict(state)
puts "after reload: #{predictions(reloaded, batch)}  (#{(File.size(WEIGHTS) / 1e6).round(1)} MB saved)"
