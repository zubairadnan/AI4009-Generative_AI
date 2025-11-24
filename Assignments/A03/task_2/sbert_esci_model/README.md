---
tags:
- sentence-transformers
- sentence-similarity
- feature-extraction
- generated_from_trainer
- dataset_size:16039
- loss:CosineSimilarityLoss
base_model: sentence-transformers/all-MiniLM-L6-v2
widget:
- source_sentence: adidas men shoe
  sentences:
  - klickpick home inch plastic bowl set ounce large plastic cereal bowl microwave
    dishwasher safe soup bowl bpa free bowl bright color color klickpick home pc cereal
    bowl set come different color bowl used cereal salad everyday us bowl reusable
    durable dishwasher microwave safe break resistant
  - adidas men phosphere running shoe tech indigo ftwr white core black u
  - dried chile pepper pack bundle guajillo arbol ancho natural whole dried chili
    pepper intense taste flavor great mexican recipe oz total oz per bag set includes
    bag top quality dried pepper ancho pasilla guajillo chile chile pepper mild heat
    bring excellent spicy taste meal pepper naturally dried carefully packed resealable
    bag meant keep freshness quality intact mexican chile go incredibly well enchilada
    sauce salsa taco delicious dish pack set ancho arbol guajillo chile oz bag
- source_sentence: pint hlass set
  sentences:
  - men professional crop duster shirt funny sarcastic humor farting tee guy dark
    heather grey xxl gotta fart clear runway br br sacrifice comfort br br crazy dog
    shirt combined every guy love men graphic shirt comfortable fit funny joke best
    quality tee super soft cotton top line screen print ink stay vibrant look great
    cool pre shrunk tee shirt mean man never worry shrinkage tshirts help look stylish
    feel relaxed hilarious time great geek gift idea nerd sarcastic sense humor br
    br new favorite shirt br br ultra soft cotton fitted tee let men look great binging
    movie couch chillin gym expert harvested finest joke sarcastic quote movie reference
    guaranteed get laugh print novelty tee nerdy tank top house state art equipment
    look good first put significant pry hand sarcasm science making funny saying br
    br buy save br br funny shirt great brother sister mom dad rest family make ideal
    christmas birthday anniversary mother day father day st patrick day halloween
    present much fun give gift receive math get look retro tshirt present gamer br
    br happy joke br br love throwing humor face issue purchase want make right contact
    u problem leave u feedback happy purchase customer satisfaction top priority br
  - nissin ramen noodle instant noodle soup base pack beef japanese style ramen noodle
    soup base cook minute flavor package pack one package
  - nintendo super mario bros oz glass set pack super mario fan show love favorite
    video game franchise officially licensed super mario brother retro themed dungeon
    fire pint glass set ounce fit generous amount favorite beverage enjoy drink sporting
    favorite video game character
- source_sentence: luggage buckle strap
  sentences:
  - eesteck set inch flat dual adjustable plastic quick side release plastic buckle
    tri glide slide luggage strap pet collar backpack repairing black fit mm webbing
    strap p buckle made high quality polyoxymethylene b pom b feature good b flexibility
    b strong b pulling b b thicker b b durable b standard buckle easy b one handed
    b release design adjustable webbing length side great backpack bracelet purse
    lanyard dog collar belt etc br br b package b br pc plastic buckle fit mm webbing
    strap br pc tri glide slide fit mm webbing strap br p
  - bezox heavy duty podiatrist toenail clipper thick ingrown nail stainless steel
    toe nail cutter w leather case packaging save others embarrassment br b dirty
    toe make people fall nose b br keep calm clean toe home bezox heavy duty toe nail
    clipper specially designed thick ingrown toenail br br bezox toenail clipper made
    b medical grade stainless steel b sharp cutter cut b thick stubborn nail cuticle
    b br br b super easy clean b br br soap water common sense best disinfectant william
    osler br br since bezox toenail clipper made heavy duty high grade stainless steel
    corrosion resistant prevents rust formation protects underlying metal br william
    osler rightly said using common sense sanitize disinfect soap water use br br
    b annoying ingrown toenail b br br make life simple bezox toenail clipper br br
    ingrown nail pain neck causing excruciating pain edginess removed timely br rush
    podiatrist removing ingrown toenail br let bezox clipper professional job slide
    excellent grip reach hard reach area effectively heavy duty little pressure needed
    cut toenail br br b ideal choice senior b br br old problem require new solution
    br br sick tired fragile toenail clipper cut thick senior toenail away br advanced
    bezox heavy duty toenail clipper make job easy steady wide jaw open b inch wide
    b ultra sharp curved tip calmly trim ingrown nail feature easy ergonomic anti
    slip handle prevents slipping sliding clipper hand br br
  - sir perky bottle opener fairly odd novelty funny raunchy beer gag gift
- source_sentence: bearpaw boot men
  sentences:
  - disney frozen ii deluxe figure play set flurry fun recreating favorite moment
    disney frozen ii anna elsa olaf sven kristoff nokk piece deluxe figure play set
    heartwarming fun awaits
  - bearpaw men teton black boot size adventure thing check men teton boot waterproof
    constructed upper feature fleece mesh liner keep foot warm dry hiker provide energy
    cozy comfort need entire hiking day
  - one multi purpose ptfe lubricant oz
- source_sentence: garmin fit band replacement
  sentences:
  - marvel little boy captain america costume hoodie mask navy boy captain america
    costume hoodie zip jacket side pocket soft fleece inner lining hood mesh mask
    child see hood pulled costume hoodie based captain america suit seen avenger endgame
    movie navy blue cotton polyester machine washable imported
  - set antique white pleated medium empire lamp shade top x bottom x high spider
    replacement harp finial brentwood brentwood lamp shade collection set lamp shade
    offer classic look table lamp shade come white fabric feature mushroom pleat brass
    finish spider
  - notocity compatible garmin vivofit watch band sport watch strap garmin vivofit
    jr vivofit jr vivofit flower starry teal large soft silicone watch band fit forvivofit
    jr garmin vivofit jr garmin vivofit smartwatch
pipeline_tag: sentence-similarity
library_name: sentence-transformers
metrics:
- pearson_cosine
- spearman_cosine
model-index:
- name: SentenceTransformer based on sentence-transformers/all-MiniLM-L6-v2
  results:
  - task:
      type: semantic-similarity
      name: Semantic Similarity
    dataset:
      name: Unknown
      type: unknown
    metrics:
    - type: pearson_cosine
      value: 0.46853169805957146
      name: Pearson Cosine
    - type: spearman_cosine
      value: 0.3204771379583809
      name: Spearman Cosine
---

# SentenceTransformer based on sentence-transformers/all-MiniLM-L6-v2

This is a [sentence-transformers](https://www.SBERT.net) model finetuned from [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2). It maps sentences & paragraphs to a 384-dimensional dense vector space and can be used for semantic textual similarity, semantic search, paraphrase mining, text classification, clustering, and more.

## Model Details

### Model Description
- **Model Type:** Sentence Transformer
- **Base model:** [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) <!-- at revision c9745ed1d9f207416be6d2e6f8de32d1f16199bf -->
- **Maximum Sequence Length:** 256 tokens
- **Output Dimensionality:** 384 dimensions
- **Similarity Function:** Cosine Similarity
<!-- - **Training Dataset:** Unknown -->
<!-- - **Language:** Unknown -->
<!-- - **License:** Unknown -->

### Model Sources

- **Documentation:** [Sentence Transformers Documentation](https://sbert.net)
- **Repository:** [Sentence Transformers on GitHub](https://github.com/UKPLab/sentence-transformers)
- **Hugging Face:** [Sentence Transformers on Hugging Face](https://huggingface.co/models?library=sentence-transformers)

### Full Model Architecture

```
SentenceTransformer(
  (0): Transformer({'max_seq_length': 256, 'do_lower_case': False}) with Transformer model: BertModel 
  (1): Pooling({'word_embedding_dimension': 384, 'pooling_mode_cls_token': False, 'pooling_mode_mean_tokens': True, 'pooling_mode_max_tokens': False, 'pooling_mode_mean_sqrt_len_tokens': False, 'pooling_mode_weightedmean_tokens': False, 'pooling_mode_lasttoken': False, 'include_prompt': True})
  (2): Normalize()
)
```

## Usage

### Direct Usage (Sentence Transformers)

First install the Sentence Transformers library:

```bash
pip install -U sentence-transformers
```

Then you can load this model and run inference.
```python
from sentence_transformers import SentenceTransformer

# Download from the 🤗 Hub
model = SentenceTransformer("sentence_transformers_model_id")
# Run inference
sentences = [
    'garmin fit band replacement',
    'notocity compatible garmin vivofit watch band sport watch strap garmin vivofit jr vivofit jr vivofit flower starry teal large soft silicone watch band fit forvivofit jr garmin vivofit jr garmin vivofit smartwatch',
    'marvel little boy captain america costume hoodie mask navy boy captain america costume hoodie zip jacket side pocket soft fleece inner lining hood mesh mask child see hood pulled costume hoodie based captain america suit seen avenger endgame movie navy blue cotton polyester machine washable imported',
]
embeddings = model.encode(sentences)
print(embeddings.shape)
# [3, 384]

# Get the similarity scores for the embeddings
similarities = model.similarity(embeddings, embeddings)
print(similarities.shape)
# [3, 3]
```

<!--
### Direct Usage (Transformers)

<details><summary>Click to see the direct usage in Transformers</summary>

</details>
-->

<!--
### Downstream Usage (Sentence Transformers)

You can finetune this model on your own dataset.

<details><summary>Click to expand</summary>

</details>
-->

<!--
### Out-of-Scope Use

*List how the model may foreseeably be misused and address what users ought not to do with the model.*
-->

## Evaluation

### Metrics

#### Semantic Similarity

* Evaluated with [<code>EmbeddingSimilarityEvaluator</code>](https://sbert.net/docs/package_reference/sentence_transformer/evaluation.html#sentence_transformers.evaluation.EmbeddingSimilarityEvaluator)

| Metric              | Value      |
|:--------------------|:-----------|
| pearson_cosine      | 0.4685     |
| **spearman_cosine** | **0.3205** |

<!--
## Bias, Risks and Limitations

*What are the known or foreseeable issues stemming from this model? You could also flag here known failure cases or weaknesses of the model.*
-->

<!--
### Recommendations

*What are recommendations with respect to the foreseeable issues? For example, filtering explicit content.*
-->

## Training Details

### Training Dataset

#### Unnamed Dataset

* Size: 16,039 training samples
* Columns: <code>sentence_0</code>, <code>sentence_1</code>, and <code>label</code>
* Approximate statistics based on the first 1000 samples:
  |         | sentence_0                                                                       | sentence_1                                                                         | label                                                          |
  |:--------|:---------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------|:---------------------------------------------------------------|
  | type    | string                                                                           | string                                                                             | float                                                          |
  | details | <ul><li>min: 2 tokens</li><li>mean: 6.17 tokens</li><li>max: 15 tokens</li></ul> | <ul><li>min: 3 tokens</li><li>mean: 74.21 tokens</li><li>max: 256 tokens</li></ul> | <ul><li>min: 0.0</li><li>mean: 0.86</li><li>max: 1.0</li></ul> |
* Samples:
  | sentence_0                                   | sentence_1                                                                                                                                                                                                                                                                                         | label            |
  |:---------------------------------------------|:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:-----------------|
  | <code>energen c electrolutes</code>          | <code>emergen c count super orange flavor month supply dietary supplement fizzy drink mix mg vitamin c ounce packet caffeine free</code>                                                                                                                                                           | <code>1.0</code> |
  | <code>doom</code>                            | <code>doom patrol season trailer</code>                                                                                                                                                                                                                                                            | <code>1.0</code> |
  | <code>knife set kitchen without block</code> | <code>dearithe black piece chef knife set dishwasher safe professional high carbon stainless steel knife block set sharp kitchen knife set plus steak knife dearithe piece kitchen knife set contain ultra sharp high carbon stainless steel knife pp handle plus two full tang steak knife</code> | <code>1.0</code> |
* Loss: [<code>CosineSimilarityLoss</code>](https://sbert.net/docs/package_reference/sentence_transformer/losses.html#cosinesimilarityloss) with these parameters:
  ```json
  {
      "loss_fct": "torch.nn.modules.loss.MSELoss"
  }
  ```

### Training Hyperparameters
#### Non-Default Hyperparameters

- `eval_strategy`: steps
- `per_device_train_batch_size`: 32
- `per_device_eval_batch_size`: 32
- `num_train_epochs`: 30
- `multi_dataset_batch_sampler`: round_robin

#### All Hyperparameters
<details><summary>Click to expand</summary>

- `overwrite_output_dir`: False
- `do_predict`: False
- `eval_strategy`: steps
- `prediction_loss_only`: True
- `per_device_train_batch_size`: 32
- `per_device_eval_batch_size`: 32
- `per_gpu_train_batch_size`: None
- `per_gpu_eval_batch_size`: None
- `gradient_accumulation_steps`: 1
- `eval_accumulation_steps`: None
- `torch_empty_cache_steps`: None
- `learning_rate`: 5e-05
- `weight_decay`: 0.0
- `adam_beta1`: 0.9
- `adam_beta2`: 0.999
- `adam_epsilon`: 1e-08
- `max_grad_norm`: 1
- `num_train_epochs`: 30
- `max_steps`: -1
- `lr_scheduler_type`: linear
- `lr_scheduler_kwargs`: {}
- `warmup_ratio`: 0.0
- `warmup_steps`: 0
- `log_level`: passive
- `log_level_replica`: warning
- `log_on_each_node`: True
- `logging_nan_inf_filter`: True
- `save_safetensors`: True
- `save_on_each_node`: False
- `save_only_model`: False
- `restore_callback_states_from_checkpoint`: False
- `no_cuda`: False
- `use_cpu`: False
- `use_mps_device`: False
- `seed`: 42
- `data_seed`: None
- `jit_mode_eval`: False
- `use_ipex`: False
- `bf16`: False
- `fp16`: False
- `fp16_opt_level`: O1
- `half_precision_backend`: auto
- `bf16_full_eval`: False
- `fp16_full_eval`: False
- `tf32`: None
- `local_rank`: 0
- `ddp_backend`: None
- `tpu_num_cores`: None
- `tpu_metrics_debug`: False
- `debug`: []
- `dataloader_drop_last`: False
- `dataloader_num_workers`: 0
- `dataloader_prefetch_factor`: None
- `past_index`: -1
- `disable_tqdm`: False
- `remove_unused_columns`: True
- `label_names`: None
- `load_best_model_at_end`: False
- `ignore_data_skip`: False
- `fsdp`: []
- `fsdp_min_num_params`: 0
- `fsdp_config`: {'min_num_params': 0, 'xla': False, 'xla_fsdp_v2': False, 'xla_fsdp_grad_ckpt': False}
- `fsdp_transformer_layer_cls_to_wrap`: None
- `accelerator_config`: {'split_batches': False, 'dispatch_batches': None, 'even_batches': True, 'use_seedable_sampler': True, 'non_blocking': False, 'gradient_accumulation_kwargs': None}
- `deepspeed`: None
- `label_smoothing_factor`: 0.0
- `optim`: adamw_torch
- `optim_args`: None
- `adafactor`: False
- `group_by_length`: False
- `length_column_name`: length
- `ddp_find_unused_parameters`: None
- `ddp_bucket_cap_mb`: None
- `ddp_broadcast_buffers`: False
- `dataloader_pin_memory`: True
- `dataloader_persistent_workers`: False
- `skip_memory_metrics`: True
- `use_legacy_prediction_loop`: False
- `push_to_hub`: False
- `resume_from_checkpoint`: None
- `hub_model_id`: None
- `hub_strategy`: every_save
- `hub_private_repo`: None
- `hub_always_push`: False
- `hub_revision`: None
- `gradient_checkpointing`: False
- `gradient_checkpointing_kwargs`: None
- `include_inputs_for_metrics`: False
- `include_for_metrics`: []
- `eval_do_concat_batches`: True
- `fp16_backend`: auto
- `push_to_hub_model_id`: None
- `push_to_hub_organization`: None
- `mp_parameters`: 
- `auto_find_batch_size`: False
- `full_determinism`: False
- `torchdynamo`: None
- `ray_scope`: last
- `ddp_timeout`: 1800
- `torch_compile`: False
- `torch_compile_backend`: None
- `torch_compile_mode`: None
- `include_tokens_per_second`: False
- `include_num_input_tokens_seen`: False
- `neftune_noise_alpha`: None
- `optim_target_modules`: None
- `batch_eval_metrics`: False
- `eval_on_start`: False
- `use_liger_kernel`: False
- `liger_kernel_config`: None
- `eval_use_gather_object`: False
- `average_tokens_across_devices`: False
- `prompts`: None
- `batch_sampler`: batch_sampler
- `multi_dataset_batch_sampler`: round_robin

</details>

### Training Logs
| Epoch  | Step | Training Loss | spearman_cosine |
|:------:|:----:|:-------------:|:---------------:|
| 0.7968 | 200  | -             | 0.2686          |
| 1.0    | 251  | -             | 0.2511          |
| 1.5936 | 400  | -             | 0.2733          |
| 1.9920 | 500  | 0.1179        | -               |
| 2.0    | 502  | -             | 0.2973          |
| 2.3904 | 600  | -             | 0.3078          |
| 3.0    | 753  | -             | 0.3205          |


### Framework Versions
- Python: 3.11.13
- Sentence Transformers: 4.1.0
- Transformers: 4.53.3
- PyTorch: 2.6.0+cu124
- Accelerate: 1.9.0
- Datasets: 4.4.1
- Tokenizers: 0.21.2

## Citation

### BibTeX

#### Sentence Transformers
```bibtex
@inproceedings{reimers-2019-sentence-bert,
    title = "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks",
    author = "Reimers, Nils and Gurevych, Iryna",
    booktitle = "Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing",
    month = "11",
    year = "2019",
    publisher = "Association for Computational Linguistics",
    url = "https://arxiv.org/abs/1908.10084",
}
```

<!--
## Glossary

*Clearly define terms in order to be accessible across audiences.*
-->

<!--
## Model Card Authors

*Lists the people who create the model card, providing recognition and accountability for the detailed work that goes into its construction.*
-->

<!--
## Model Card Contact

*Provides a way for people who have updates to the Model Card, suggestions, or questions, to contact the Model Card authors.*
-->