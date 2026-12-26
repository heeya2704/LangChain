# Section A — Concept Application (M16-A1)

---

## Scenario S1 — Pickle vs. Joblib for Production Scikit-Learn Deployment

Both Pickle and Joblib serialize Python objects to disk, yet **Joblib** is better suited for scikit-learn models because it optimizes storage and streaming of large NumPy arrays with optional compression, keeping model files smaller and startup loading faster in a Flask service. Using `delivery_model.joblib` loaded once at Flask app startup cleanly supports several hundred requests per hour with minimal memory overhead. However, both formats execute arbitrary code during deserialization, so loading untrusted files poses a severe security risk. Additionally, if the production Flask container runs a different Python, scikit-learn, or NumPy version than the training notebook, both serializers risk `UnpicklingError`, attribute mismatches, or silent numerical drift.

---

## Scenario S2 — Variational Autoencoder (VAE) vs. Stable Diffusion for Dish Imagery

A **Variational Autoencoder (VAE)** encodes images into a smooth Gaussian latent space and reconstructs them in one decoder pass, which frequently yields overly smoothed, blurry textures and lacks rich fine-grained conditioning on text prompts. By contrast, **Stable Diffusion** operates as a latent diffusion model that iteratively denoises random latent noise conditioned on CLIP text embeddings and an optional reference image (via img2img or ControlNet), then decodes crisp, high-resolution imagery. For a production marketing pipeline requiring realistic, appetizing promotional dish photos from text plus a plated meal reference, **Stable Diffusion** is far more appropriate because it preserves food composition while generating sharp lighting, textures, and plating details.

---

## Scenario S3 — GPT (Decoder-Only) vs. BERT (Encoder-Only) Architectures

For **(1) answering open-ended questions**, a **GPT-style decoder-only** model is best suited because its **causal (unidirectional) masked self-attention** predicts one token after another conditioned on all preceding tokens, enabling fluent, coherent text generation. For **(2) classifying customer reviews** into Positive, Neutral, or Negative, a **BERT-style encoder-only** model is better suited because its **bidirectional self-attention** encodes every word using both left and right context simultaneously. This bidirectional representation captures subtle negations and sentiment cues across the whole review in a single forward pass, making BERT far more accurate and efficient for fixed-label analytics classification.

---

## Scenario S4 — Zero-Shot vs. Few-Shot Prompting for Support Categorisation

**Zero-shot prompting** supplies only task instructions and category names with no examples, whereas **few-shot prompting** embeds a small set of labelled demonstrations inside the prompt to guide tone, boundaries, and output format. Given 3 annotated complaint–response pairs per unseen category (`wrong item delivered`, `packaging damaged`, `missing cutlery`), **few-shot prompting** is the clear choice because those few examples fit comfortably in the context window and dramatically reduce misclassification and inconsistent phrasing. To maximize quality, structure the prompt with a clear support-agent system role and formatting rules, followed by the balanced 3-shot `Complaint / Category / Response` examples, and conclude with the live complaint and an explicit response template cue.

---

## Scenario S5 — LangChain Agent with Tools vs. Simple LLMChain

A straightforward `LLMChain` executes a single fixed prompt-to-LLM call with no ability to inspect external systems, whereas a **LangChain agent** uses the LLM as a reasoning engine to select tools, pass structured arguments, read live API observations, and iterate until the request is fulfilled. Because the food ordering assistant must check live restaurant availability, invoke an ETA prediction API, and validate discount codes dynamically, an **agent with tools** is the appropriate choice. However, agents introduce two notable risks: (1) higher latency, token cost, and potential infinite reasoning loops across multiple tool steps, and (2) unsafe or malformed tool calls triggered by ambiguous inputs or prompt injection.

---

## Scenario S6 — Fine-Tuning vs. RAG for Daily-Updated Policy & Menu Q&A

**Fine-tuning** bakes knowledge into model weights, making daily menu updates costly and slow to retrain, leaving a higher risk of hallucinated prices or policy clauses, and embedding internal data directly inside shared model parameters. **Retrieval-Augmented Generation (RAG)** stores the 500-page policy and daily menu in an external vector index, so daily updates only require re-indexing changed menu items, retrieved excerpts ground answers with citations to cut hallucinations, and access filters protect data privacy without altering weights. Therefore, **RAG is far more suitable** for this daily-updated Q&A bot, though it still carries limitations such as missed answers from poor chunking or retrieval errors, added search latency, and context-window crowding across long multi-section policies.
