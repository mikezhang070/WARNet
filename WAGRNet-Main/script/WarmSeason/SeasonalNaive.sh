dataset="WarmSeason"
model="SeasonalNaive"

# Data settings
lag=12
horizon=12
val_ratio=0.2
test_ratio=0.2
num_nodes=6
tod=False
normalizer="std"
column_wise=False
default_graph=True
steps_per_day=144
days_per_week=7

# Training settings
batch_size=64
epochs=50
lr_init=0.003
weight_decay=0.0
lr_decay=False
lr_decay_rate=0.3
lr_decay_step="5,20,40,70"
early_stop=True
early_stop_patience=15
loss_func="mae"
seed=10
grad_norm=False
max_grad_norm=5
real_value=True

# Model settings (common defaults; unused fields are ignored by some models)
input_dim=1
output_dim=1
embed_dim=12
rnn_units=64
num_layers=1
cheb_k=2
use_day=True
use_week=False
seq_len="$lag"
lifting_kernel_size=4
regu_details=0.1
regu_approx=0.1

python run.py \
  --dataset "$dataset" \
  --model "$model" \
  --mode train \
  --lag "$lag" \
  --horizon "$horizon" \
  --val_ratio "$val_ratio" \
  --test_ratio "$test_ratio" \
  --num_nodes "$num_nodes" \
  --tod "$tod" \
  --normalizer "$normalizer" \
  --column_wise "$column_wise" \
  --default_graph "$default_graph" \
  --steps_per_day "$steps_per_day" \
  --days_per_week "$days_per_week" \
  --batch_size "$batch_size" \
  --epochs "$epochs" \
  --lr_init "$lr_init" \
  --weight_decay "$weight_decay" \
  --lr_decay "$lr_decay" \
  --lr_decay_rate "$lr_decay_rate" \
  --lr_decay_step "$lr_decay_step" \
  --early_stop "$early_stop" \
  --early_stop_patience "$early_stop_patience" \
  --loss_func "$loss_func" \
  --seed "$seed" \
  --grad_norm "$grad_norm" \
  --max_grad_norm "$max_grad_norm" \
  --real_value "$real_value" \
  --input_dim "$input_dim" \
  --output_dim "$output_dim" \
  --embed_dim "$embed_dim" \
  --rnn_units "$rnn_units" \
  --num_layers "$num_layers" \
  --cheb_k "$cheb_k" \
  --use_day "$use_day" \
  --use_week "$use_week" \
  --seq_len "$seq_len" \
  --lifting_kernel_size "$lifting_kernel_size" \
  --regu_details "$regu_details" \
  --regu_approx "$regu_approx"
