# Demo corpus (27 short topic documents carried over from the original project)
DEMO = [
 {
  "name": "neural_architecture_survey.txt",
  "text": "Deep neural networks convolutional layers backpropagation gradient descent weight initialization batch normalization dropout regularization activation functions ReLU sigmoid softmax loss function cross entropy mean squared error optimizer Adam SGD learning rate schedule epochs training validation overfitting underfitting hyperparameter tuning architecture design residual connections skip connections attention mechanism"
 },
 {
  "name": "transformer_attention_mechanisms.txt",
  "text": "Transformer architecture self-attention multi-head attention positional encoding encoder decoder BERT GPT language model pre-training fine-tuning masked language modeling next sentence prediction token embeddings feed-forward layers layer normalization scaled dot-product attention query key value matrices sequence to sequence translation summarization question answering"
 },
 {
  "name": "gradient_descent_optimization.txt",
  "text": "Gradient descent optimization stochastic mini-batch momentum Nesterov accelerated gradient Adagrad RMSprop Adam Adamax weight decay L1 L2 regularization learning rate warmup cosine annealing loss landscape saddle points local minima global minimum convergence divergence batch size gradient clipping exploding vanishing gradients"
 },
 {
  "name": "cnn_image_classification.txt",
  "text": "Convolutional neural network image classification feature maps pooling layers stride padding filter kernel AlexNet VGG ResNet DenseNet EfficientNet transfer learning ImageNet CIFAR dataset augmentation flipping rotation cropping normalization batch size accuracy top-5 error recognition object categories"
 },
 {
  "name": "reinforcement_learning_basics.txt",
  "text": "Reinforcement learning agent environment reward policy value function Q-learning temporal difference Bellman equation exploration exploitation epsilon-greedy actor-critic PPO DQN deep Q-network Atari game playing state action space Markov decision process discount factor episode trajectory reward shaping"
 },
 {
  "name": "generative_adversarial_networks.txt",
  "text": "Generative adversarial network GAN generator discriminator minimax game training instability mode collapse Wasserstein distance gradient penalty conditional GAN StyleGAN CycleGAN image synthesis data augmentation latent space interpolation progressive growing spectral normalization batch normalization image generation"
 },
 {
  "name": "recurrent_neural_networks.txt",
  "text": "Recurrent neural network LSTM long short-term memory gated recurrent unit GRU vanishing gradient problem sequence modeling time series prediction language modeling text generation bidirectional RNN encoder decoder sequence to sequence hidden state cell state forget gate input gate output gate peephole connections"
 },
 {
  "name": "hyperparameter_optimization.txt",
  "text": "Hyperparameter optimization neural architecture search grid search random search Bayesian optimization Gaussian process acquisition function exploration exploitation hyperband successive halving early stopping cross validation k-fold stratified learning rate hidden units layers dropout rate weight decay batch size epochs"
 },
 {
  "name": "model_interpretability.txt",
  "text": "Model interpretability explainability SHAP LIME saliency maps gradient visualization attention weights feature importance attribution methods decision boundaries black box models fairness bias detection adversarial examples robustness testing uncertainty quantification calibration conformal prediction"
 },
 {
  "name": "bert_fine_tuning_nlp.txt",
  "text": "BERT bidirectional encoder representations transformers fine-tuning downstream tasks text classification named entity recognition question answering sentiment analysis token classification sentence embeddings RoBERTa ALBERT DistilBERT XLNet ELECTRA pre-trained language model transfer learning masked token prediction"
 },
 {
  "name": "sentiment_analysis_methods.txt",
  "text": "Sentiment analysis opinion mining positive negative neutral polarity subjectivity lexicon-based approach machine learning deep learning aspect-level document-level twitter reviews product ratings VADER TextBlob SentiWordNet aspect extraction opinion target supervised unsupervised cross-domain transfer"
 },
 {
  "name": "text_preprocessing_pipeline.txt",
  "text": "Text preprocessing tokenization stopword removal stemming lemmatization part of speech tagging named entity recognition dependency parsing TF-IDF term frequency inverse document frequency bag of words n-gram features word embeddings Word2Vec GloVe FastText sentence transformers semantic similarity cosine distance"
 },
 {
  "name": "information_extraction_ie.txt",
  "text": "Information extraction named entity recognition relation extraction event detection coreference resolution knowledge graph construction open information extraction dependency parsing constituency parsing semantic role labeling question answering reading comprehension fact verification slot filling template filling"
 },
 {
  "name": "topic_modeling_lda.txt",
  "text": "Topic modeling latent Dirichlet allocation LDA non-negative matrix factorization NMF probabilistic latent semantic analysis coherence score perplexity topic distribution document-topic word-topic Gibbs sampling variational inference hyperparameter alpha beta topics corpus vocabulary document clustering"
 },
 {
  "name": "machine_translation_seq2seq.txt",
  "text": "Machine translation sequence to sequence neural encoder decoder attention mechanism beam search BLEU score multilingual translation zero-shot cross-lingual transfer language pairs vocabulary subword tokenization byte pair encoding sentence piece parallel corpus alignment bilingual evaluation understudy"
 },
 {
  "name": "text_summarization.txt",
  "text": "Text summarization extractive abstractive sentence scoring TF-IDF graph-based TextRank ROUGE metric recall precision F1 pointer networks copy mechanism BART T5 PEGASUS abstractive generation faithfulness factual consistency document compression news summarization scientific article summary"
 },
 {
  "name": "etl_pipeline_design.txt",
  "text": "ETL pipeline extract transform load data warehouse data lake Apache Spark Kafka streaming batch processing Apache Airflow orchestration DAG workflow scheduling partitioning bucketing schema evolution data quality validation data lineage metadata management delta lake ACID transactions CDC change data capture"
 },
 {
  "name": "data_warehouse_architecture.txt",
  "text": "Data warehouse architecture star schema snowflake schema dimensional modeling fact tables dimension tables slowly changing dimensions SCD Kimball Inmon approach OLAP data cube aggregation columnar storage Parquet ORC compression Redshift BigQuery Snowflake data mart analytical queries business intelligence reporting"
 },
 {
  "name": "stream_processing_kafka.txt",
  "text": "Stream processing Apache Kafka topics partitions consumer groups producer offset commit replication fault tolerance Kafka Streams Flink Spark Streaming windowing operations tumbling sliding session windows watermarks event time processing time late data exactly once semantics backpressure throughput latency"
 },
 {
  "name": "data_quality_monitoring.txt",
  "text": "Data quality monitoring completeness accuracy consistency timeliness validity uniqueness data profiling anomaly detection statistical tests Great Expectations dbt data build tool data contracts schema registry data catalog metadata lineage observability alerting SLA data drift distribution shift feature store"
 },
 {
  "name": "distributed_storage_systems.txt",
  "text": "Distributed storage HDFS Hadoop distributed file system S3 object storage replication consistency availability partition tolerance CAP theorem eventual consistency ACID BASE transactions distributed transactions two-phase commit sharding horizontal scaling columnar storage block storage file system"
 },
 {
  "name": "yolo_object_detection.txt",
  "text": "YOLO object detection real-time anchor boxes grid cells bounding box regression confidence score intersection over union non-maximum suppression YOLOv8 backbone feature pyramid network FPN detection head loss function CIoU DIoU GIoU mosaic augmentation multi-scale training COCO dataset mAP benchmark"
 },
 {
  "name": "image_segmentation_methods.txt",
  "text": "Image segmentation semantic instance panoptic U-Net encoder decoder skip connections Mask RCNN region proposal network ROI pooling feature pyramid FCN fully convolutional Cityscapes COCO ADE20K mean IoU pixel accuracy boundary detection contour superpixel watershed graph cut CRF conditional random field"
 },
 {
  "name": "resnet_depth_analysis.txt",
  "text": "ResNet residual networks identity mapping skip connections deep learning VGG depth degradation problem residual block bottleneck architecture ResNet-50 ResNet-101 ResNet-152 feature reuse batch normalization ReLU ImageNet top-1 accuracy weight initialization He initialization gradient flow training convergence"
 },
 {
  "name": "pose_estimation_keypoints.txt",
  "text": "Human pose estimation keypoint detection skeleton heatmap regression part affinity fields OpenPose HRNet stacked hourglass top-down bottom-up approach COCO keypoints dataset joint detection occlusion handling multi-person pose 2D 3D lifting depth estimation action recognition gesture recognition"
 },
 {
  "name": "medical_image_analysis.txt",
  "text": "Medical image analysis CT scan MRI X-ray pathology slide segmentation classification diagnosis detection tumor lesion organ segmentation U-Net attention gates transfer learning data augmentation class imbalance Dice loss focal loss MONAI nnU-Net chest X-ray COVID detection retinal fundus glaucoma screening"
 },
 {
  "name": "video_action_recognition.txt",
  "text": "Video understanding action recognition temporal modeling 3D convolutions optical flow two-stream networks I3D SlowFast Kinetics dataset UCF101 HMDB51 clip sampling temporal shift module self-supervised pre-training contrastive learning skeleton based graph convolutional networks transformer video classification"
 }
]
