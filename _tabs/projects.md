---
layout: page
icon: fas fa-briefcase
order: 6
---

<link rel="icon" type="image/x-icon" href="{{ '/assets/img/favicons/ild01@4x.ico' | relative_url }}">

## Hackathon Projects

<article class="proj" markdown="1">
<div class="proj-head">
<div class="proj-logo proj-img" style="background-image: url('{{ '/assets/img/logos/ai-crafters.webp' | relative_url }}')" aria-hidden="true"></div>
<div>
<div class="proj-title">DialFlow: Gen‑AI Voice Agent</div>
<div class="proj-sub">1st prize, AI Crafters hackathon, Casablanca, 2025</div>
</div>
</div>
<p class="proj-summary">A customizable AI voice agent that answers multilingual customer calls, automates tasks and reports on them.</p>
<div class="proj-tags"><span>Twilio</span><span>FastAPI</span><span>Redis</span><span>ElevenLabs</span><span>LangChain</span></div>
<div class="proj-links"><a href="https://github.com/IbLahlou/dialflow" target="_blank" rel="noopener">Code on GitHub</a><a href="https://www.linkedin.com/company/aicrafters/" target="_blank" rel="noopener">AI Crafters</a></div>
<details markdown="1">
<summary>Details</summary>

- Award: 1st place, First Moroccan Gen‑AI Voice Bot Hackathon by AI Crafters @ Technopark (MITC), Casablanca
- Mission: customizable AI voice agent for multilingual customer service with task automation and analytics
- Stack: Twilio (voice/telephony), FastAPI (real‑time API), Redis (state/caching/queues), ElevenLabs (TTS), LangChain (prompt/flow orchestration)
- Architecture:
  - Voice call ingestion via Twilio; secure webhooks and call session management
  - Streaming pipeline: FastAPI WebSocket endpoints with back‑pressure; worker isolation for TTS/STT tasks
  - State and rate control via Redis (session state, throttling, caching of prompt/tool results)
  - Orchestrated dialogs using LangChain tools/agents; deterministic prompt versioning and audit
  - Observability: latency percentiles, error budgets, call completion funnels, per‑intent success metrics
- Reliability & scale: adaptive batching for synthesis, retry policies and circuit breakers, canary releases for new prompt versions
- Value: production‑ready voice assistant foundation with measurable service KPIs and cost controls; accelerates integration for Moroccan businesses

</details>
</article>

<article class="proj" markdown="1">
<div class="proj-head">
<div class="proj-logo proj-img" style="background-image: url('{{ '/assets/img/logos/sdaia.webp' | relative_url }}')" aria-hidden="true"></div>
<div>
<div class="proj-title">Arabic Learning Platform for Children</div>
<div class="proj-sub">Allam Challenge finals, Riyadh, 2024, team Atlas Innovators</div>
</div>
</div>
<p class="proj-summary">An interactive Arabic learning platform where the Allam model can see, hear, speak and generate images. I built the backend.</p>
<img class="proj-media" src="{{ '/assets/img/projects/allam-platform.webp' | relative_url }}" width="1280" height="570" alt="Architecture: Allam with speech and image models behind a children and parent interface">
<div class="proj-tags"><span>FastAPI</span><span>Allam</span><span>IBM watsonx</span><span>Whisper</span><span>XTTS</span><span>FLUX.1</span><span>MySQL</span></div>
<div class="proj-links"><a href="https://www.linkedin.com/company/sdaia-ksa/" target="_blank" rel="noopener">SDAIA</a></div>
<details markdown="1">
<summary>Details</summary>

- Event: Allam Challenge 2024 Finals, Riyadh (Sep 7–10); team Atlas Innovators — Othman Moussaoui, Ismail Hamdach, Hicham Maghraoui, Ibrahim Lahlou
- Mission: interactive Arabic learning platform for children; enable Allam LLM in IBM WatsonX to “see”, “hear”, “speak”, and “generate images”
- Backend role:
  - FastAPI service exposing clean endpoints for model inference and multimodal interactions
  - Child/parent management: entity modeling, authentication/authorization, and session handling
  - MySQL storage for profiles and insights (engagement, progress, comprehension metrics) to personalize learning
  - Integration as the final stage: endpoint governance, schema contracts, and reliability checks before demo
- Architecture: modular services for perception (vision/audio), TTS/ASR, and LLM reasoning; deterministic prompt versions and telemetry for education KPIs
  - Components:
    - Vector store and document embeddings for semantic search over educational content
    - LLM serving backend with Allam and open‑source models: Whisper Large v3 (ASR), XTTS (TTS), FLUX.1 (text‑to‑image), vision modules
    - Providers for inference acceleration and model variety (e.g., Groq)
    - Database: MySQL for child/parent profiles and insight metrics
    - Profiling backend: Node.js and FastAPI integration for endpoint management and telemetry
    - Frontend: Axios and fetch bridge to modules (Story, Chatbot, Parent Interface, Child Interface, Authentication, Quiz)
- Value: production‑aligned backend foundation that supports safe, measurable, and adaptive learning experiences for kids

</details>
</article>

## Internship Projects


<article class="proj" markdown="1">
<div class="proj-head">
<div class="proj-logo" aria-hidden="true" style="background:#fff url({{ '/assets/img/logos/dice.webp' | relative_url }}) center / 80% no-repeat"></div>
<div>
<div class="proj-title">Forensic Image Feature Matching</div>
<div class="proj-sub">DICE | DATALAB</div>
</div>
</div>
<p class="proj-summary">A production model-serving application for matching features between forensic images, with online quality monitoring.</p>
<img class="proj-media" src="{{ '/assets/img/projects/forensic-pipeline.webp' | relative_url }}" width="1280" height="610" alt="Architecture: data checks and experiments, then deployment with Yatai on a K3s cluster with monitoring">
<div class="proj-tags"><span>FastAPI</span><span>BentoML</span><span>Docker</span><span>MLflow</span><span>Drift detection</span></div>
<details markdown="1">
<summary>Details</summary>

- Scope: designed and operated a production model‑serving app for forensic image feature matching with online quality monitoring
- Stack: FastAPI/BentoML, Docker/Docker Compose, MLflow, KS‑based drift detection, separate ML workers and web workers for concurrency; Kubernetes/ECS‑ready
- Key challenges solved:
  - Scalable concurrency: isolated ML workers for heavy inference, web workers for HTTP handling; tunable worker pools and adaptive batching
  - Reproducibility: MLflow‑tracked runs with pinned data/model/code; deterministic preprocessing
  - Online monitoring: KS scores on match distributions and response latency; automated alerts and rollback strategies
  - Retrainable workflows: templated pipelines for data updates and model refresh with CI/CD gates
- Value: improved robustness under real‑world distribution shift, predictable latency, and safer deployments via progressive delivery

</details>
</article>

<article class="proj" markdown="1">
<div class="proj-head">
<div class="proj-logo" aria-hidden="true" style="background:#fff url({{ '/assets/img/logos/3d-smart-factory.webp' | relative_url }}) center / 80% no-repeat"></div>
<div>
<div class="proj-title">SpellX: Smart NLP Pipeline</div>
<div class="proj-sub">3D Smart Factory</div>
</div>
</div>
<p class="proj-summary">An end-to-end text processing pipeline with a retraining loop, deployed on AWS.</p>
<img class="proj-media" src="{{ '/assets/img/projects/smartfactory-pipeline.webp' | relative_url }}" width="1280" height="606" alt="Architecture: experiments, a retraining web application and deployment on AWS">
<div class="proj-tags"><span>AWS S3</span><span>AWS ECS</span><span>SymSpell</span><span>Flask</span><span>WSGI</span><span>DVC</span><span>GitHub Actions</span><span>Cosign</span></div>
<div class="proj-links"><a href="https://github.com/IbLahlou/SpellX" target="_blank" rel="noopener">Code on GitHub</a></div>
<details markdown="1">
<summary>Details</summary>

- Built an end‑to‑end text processing pipeline using AWS S3 for storage and SymSpell for normalization and retraining
- Served predictions via Flask + WSGI; containerized and deployed on AWS ECS with production configuration
- Introduced data quality checks and automated QoS thresholds across multiple iterations
- Value: reliable retraining loop with traceable artifacts and stable inference in production

</details>
</article>

## Engineering School Projects

<article class="proj" markdown="1">
<div class="proj-head">
<div class="proj-logo" aria-hidden="true"><i class="fas fa-stream"></i></div>
<div>
<div class="proj-title">Data Log Analysis for Anomaly Detection</div>
<div class="proj-sub">ENSA Oujda, 2023, with a teammate</div>
</div>
</div>
<p class="proj-summary">Streams server logs into a Hadoop cluster and monitors them live.</p>
<img class="proj-media" src="{{ '/assets/img/projects/data-log-pipeline.webp' | relative_url }}" width="1280" height="694" alt="Architecture: logs ingested by Flume agents, stored in HBase and monitored in Grafana">
<div class="proj-tags"><span>Hadoop</span><span>Flume</span><span>HBase</span><span>InfluxDB</span><span>Grafana</span><span>Docker</span><span>Python</span></div>
<div class="proj-links"><a href="https://github.com/IbLahlou/Data_Log_analysis" target="_blank" rel="noopener">Code on GitHub</a></div>
<details markdown="1">
<summary>Details</summary>

- Hadoop master and worker nodes on a Docker network
- Log stream ingested by Flume into HBase and HDFS
- Monitoring with InfluxDB and Grafana

</details>
</article>

<article class="proj" markdown="1">
<div class="proj-head">
<div class="proj-logo" aria-hidden="true"><i class="fas fa-temperature-low"></i></div>
<div>
<div class="proj-title">SYOCART: Real-Time Food Conservation</div>
<div class="proj-sub">ENSA Oujda, 2023, with a teammate</div>
</div>
</div>
<p class="proj-summary">Uses sensor data and machine learning to keep food at the right storage temperature.</p>
<img class="proj-media" src="{{ '/assets/img/projects/syocart-architecture.webp' | relative_url }}" width="1280" height="747" alt="Architecture: sensors and images feeding two models that are served through a web application">
<div class="proj-tags"><span>ESP32</span><span>TensorFlow</span><span>Statsmodels</span><span>Flask</span><span>Android</span><span>Google Cloud</span></div>
<div class="proj-links"><a href="https://github.com/IbLahlou/syocart_app" target="_blank" rel="noopener">Code on GitHub</a></div>
<details markdown="1">
<summary>Details</summary>

- Temperature and humidity collected from ESP32 DHT sensors
- One model identifies the food, another detects temperature thresholds
- Served through a Flask application that produces food reports

</details>
</article>

<article class="proj" markdown="1">
<div class="proj-head">
<div class="proj-logo" aria-hidden="true"><i class="fas fa-wine-glass"></i></div>
<div>
<div class="proj-title">Model Serving for Wine Quality</div>
<div class="proj-sub">ENSA Oujda, 2023, with a teammate</div>
</div>
</div>
<p class="proj-summary">An Elastic Net model taken to production with continuous integration, deployment and training.</p>
<img class="proj-media" src="{{ '/assets/img/projects/wine-quality-pipeline.webp' | relative_url }}" width="1610" height="681" alt="Five-stage training pipeline, MLflow tracking and a Flask app serving the model">
<div class="proj-tags"><span>Google Cloud Storage</span><span>MLflow</span><span>Docker</span><span>GitHub Actions</span><span>Elastic Net</span></div>
<div class="proj-links"><a href="https://github.com/IbLahlou/ElasticNet_model_e2e" target="_blank" rel="noopener">Code on GitHub</a></div>
<details markdown="1">
<summary>Details</summary>

- Incremental data ingestion into Google Cloud Storage
- Automatic tracking of model artifacts
- Continuous integration, deployment and training

</details>
</article>

## Personal Projects

<article class="proj" markdown="1">
<div class="proj-head">
<div class="proj-logo" aria-hidden="true"><i class="fas fa-utensils"></i></div>
<div>
<div class="proj-title">Milean: Food Data Intelligence</div>
<div class="proj-sub">Nutrition knowledge graph and recipe agent</div>
</div>
</div>
<p class="proj-summary">A restaurant assistant that answers from its own menu, built from USDA food data, as a first step toward a nutrition knowledge graph.</p>
<img class="proj-media" src="{{ '/assets/img/projects/milean.webp' | relative_url }}" width="1875" height="1310" alt="How the recipe menu is built from USDA data, and how the agent answers a guest from it">
<div class="proj-tags"><span>USDA FoodData Central</span><span>Knowledge graph</span><span>Graph-RAG</span><span>Agno</span><span>LiteLLM</span><span>LanceDB</span></div>
<details markdown="1">
<summary>Details</summary>

- Goal: from a meal described in plain language, work out calories, macronutrients, food interactions and dietary constraints
- Ontology: linked layers from food to nutrition tag, nutrient, body system and functional outcome, designed and not yet builtal outcome, with each link graded by evidence
- Data: nutrient values from USDA FoodData Central; tag thresholds from published standards (EU, WHO, AHA, EFSA)
- Conflicts: each effect is judged separately by area (sports, cardiovascular, metabolic and others) instead of one good or bad label
- Agent: recipe agent experiments and a comparison of language models on the data
- Limits: for healthy adults; no medical advice or disease-treatment claims

</details>
</article>

## Open Source

<div class="proj-grid proj-wide">

<article class="proj" markdown="1">
<div class="proj-head">
<div class="proj-logo" aria-hidden="true"><i class="fas fa-server"></i></div>
<div>
<div class="proj-title">inference-pipeline-template</div>
<div class="proj-sub">Template</div>
</div>
</div>
<p class="proj-summary">A reusable production inference service with health checks, metrics and CI/CD.</p>
<img class="proj-media" src="{{ '/assets/img/projects/inference-pipeline-template.webp' | relative_url }}" width="1610" height="771" alt="BentoML inference service with monitoring and a CI/CD chain">
<div class="proj-tags"><span>BentoML</span><span>Docker</span><span>CI/CD</span></div>
<div class="proj-links"><a href="https://github.com/IbLahlou/inference-pipeline-template" target="_blank" rel="noopener">Code on GitHub</a></div>
</article>

</div>

## Toolset

<div class="tool-row">
<div class="tool-group"><i class="fas fa-server" aria-hidden="true"></i> Serving</div>
<div class="proj-tags"><span>FastAPI</span><span>BentoML</span><span>Flask</span><span>Yatai</span></div>
</div>
<div class="tool-row">
<div class="tool-group"><i class="fas fa-cubes" aria-hidden="true"></i> Containers and cloud</div>
<div class="proj-tags"><span>Docker</span><span>Kubernetes</span><span>Google Cloud</span><span>AWS</span></div>
</div>
<div class="tool-row">
<div class="tool-group"><i class="fas fa-code-branch" aria-hidden="true"></i> Pipelines and delivery</div>
<div class="proj-tags"><span>Prefect</span><span>GitHub Actions</span><span>Bitbucket Pipelines</span><span>Argo CD</span><span>DVC</span></div>
</div>
<div class="tool-row">
<div class="tool-group"><i class="fas fa-chart-line" aria-hidden="true"></i> Tracking and monitoring</div>
<div class="proj-tags"><span>MLflow</span><span>Evidently</span><span>Prometheus</span><span>Grafana</span><span>k6</span></div>
</div>
<div class="tool-row">
<div class="tool-group"><i class="fas fa-database" aria-hidden="true"></i> Data</div>
<div class="proj-tags"><span>Hadoop</span><span>Flume</span><span>HBase</span><span>InfluxDB</span><span>MySQL</span><span>Redis</span></div>
</div>
<div class="tool-row">
<div class="tool-group"><i class="fas fa-brain" aria-hidden="true"></i> Models</div>
<div class="proj-tags"><span>PyTorch</span><span>TensorFlow</span><span>scikit-learn</span><span>LangChain</span></div>
</div>

<style>
.proj-media { display: block; max-width: 100%; height: auto; margin: 0 auto .8rem; background: #fff; border-radius: .5rem; }
.tool-row { display: grid; grid-template-columns: 14rem 1fr; gap: .8rem; padding: .7rem 0; border-bottom: 1px solid var(--main-border-color); }
.tool-group { font-weight: 700; color: var(--heading-color); }
.tool-group i { width: 1.5rem; color: var(--link-color); }
@media (max-width: 576px) { .tool-row { grid-template-columns: 1fr; gap: .4rem; } }
.proj { padding: 1.1rem; margin-bottom: 1rem; border: 1px solid var(--main-border-color); border-radius: .75rem; background: var(--card-bg); }
.proj-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(19rem, 1fr)); gap: 1rem; margin-bottom: 2rem; }
.proj-grid .proj { margin: 0; }
.proj-grid.proj-wide { grid-template-columns: 1fr; }
.proj-head { display: flex; gap: .9rem; align-items: center; }
.proj-logo { flex: 0 0 3rem; height: 3rem; display: flex; align-items: center; justify-content: center; border-radius: .5rem;
  border: 1px solid var(--main-border-color); font-size: 1.35rem; }
.proj-img { background: #fff center / contain no-repeat; }
.proj-title { font-weight: 700; color: var(--heading-color); line-height: 1.4; }
.proj-sub { font-size: .85rem; color: var(--text-muted-color); }
.content .proj p.proj-summary { margin: .8rem 0 .6rem; }
.proj-tags { display: flex; flex-wrap: wrap; gap: .4rem; }
.proj-tags span { font-size: .8rem; padding: .1rem .65rem; border: 1px solid var(--main-border-color); border-radius: 2rem; }
.proj-links { display: flex; flex-wrap: wrap; gap: .5rem; margin-top: .8rem; }
.content .proj-links a { padding: .2rem .9rem; border: 1px solid var(--link-color); border-radius: 2rem; font-size: .88rem; }
.proj details { margin-top: .8rem; }
.proj summary { cursor: pointer; color: var(--link-color); font-size: .9rem; }
</style>
