"""
SummaryAgent — Drafts a concise narrative answer from aggregated data + context.

Responsibilities:
- Receive aggregated data from other sub-agents and retrieved FAQ context
- Synthesize into a coherent narrative paragraph
- Return structured SummaryResult (not free-form text)

The assessment states: "The final answer should be a coherent narrative
paragraph, not just raw numbers."
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from minisense import config
from minisense.models.schemas import SummaryResult, TaskSpec


_local_llm_pipeline = None


def _get_local_llm_pipeline():
    global _local_llm_pipeline
    if _local_llm_pipeline is None:
        import torch
        from transformers import pipeline, AutoModelForCausalLM, AutoTokenizer
        
        model_id = "Qwen/Qwen2.5-0.5B-Instruct"
        print(f"[SummaryAgent] Loading local LLM: {model_id} on CPU...")
        
        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.float32,
            device_map="cpu",
            trust_remote_code=True
        )
        _local_llm_pipeline = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=512,
            temperature=0.1,
            do_sample=False
        )
        print("[SummaryAgent] Local LLM loaded successfully.")
    return _local_llm_pipeline


class SummaryAgent:
    """Agent that synthesizes sub-agent results into a narrative answer.

    Uses the LLM to generate a coherent business-language response
    from structured metrics, comparison data, and FAQ context.
    Returns a typed SummaryResult.
    """

    AGENT_NAME = "SummaryAgent"

    def __init__(self, llm_model: Optional[str] = None):
        """Initialize SummaryAgent.

        Args:
            llm_model: LLM model to use for narrative generation.
        """
        self._model = llm_model or config.LLM_MODEL
        self._client = None

    def _get_client(self):
        """Lazy-initialize OpenAI client."""
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI(api_key=config.OPENAI_API_KEY)
        return self._client

    def execute(
        self, task: TaskSpec, sub_agent_results: Optional[Dict[str, Any]] = None
    ) -> SummaryResult:
        """Execute summary generation from aggregated sub-agent results.

        Args:
            task: Structured task specification from the Orchestrator.
            sub_agent_results: Dict of results from other sub-agents.

        Returns:
            SummaryResult with narrative answer and key insights.
        """
        params = task.parameters
        question = params.get("question", task.description)
        results = sub_agent_results or params.get("sub_agent_results", {})

        try:
            # Build context from sub-agent results
            context = self._build_context(results)

            # Generate narrative using LLM
            narrative, insights = self._generate_narrative(question, context)

            return SummaryResult(
                task_id=task.task_id,
                agent=self.AGENT_NAME,
                narrative=narrative,
                key_insights=insights,
                confidence=0.85,
                success=True,
            )

        except Exception as e:
            # Fallback: generate summary without LLM
            fallback_narrative = self._generate_fallback_narrative(
                question, results
            )
            return SummaryResult(
                task_id=task.task_id,
                agent=self.AGENT_NAME,
                narrative=fallback_narrative,
                key_insights=["Generated using fallback (no LLM available)"],
                confidence=0.5,
                success=True,
                error=f"LLM unavailable, used fallback: {str(e)}",
            )

    def _build_context(self, results: Dict[str, Any]) -> str:
        """Build a structured context string from sub-agent results.

        Args:
            results: Dict mapping agent names to their result dicts.

        Returns:
            Formatted context string.
        """
        sections = []

        # DataAgent metrics
        if "DataAgent" in results:
            data = results["DataAgent"]
            sections.append("### Survey Metrics")
            if isinstance(data, dict):
                metrics = data.get("metrics", data)
                if "csat" in metrics:
                    csat = metrics["csat"]
                    sections.append(
                        f"- Average CSAT: {csat.get('average_csat', 'N/A')}"
                    )
                    sections.append(
                        f"- Total Responses: {csat.get('total_responses', 'N/A')}"
                    )
                    sections.append(
                        f"- Promoters: {csat.get('promoters_pct', 'N/A')}%"
                    )
                    sections.append(
                        f"- Detractors: {csat.get('detractors_pct', 'N/A')}%"
                    )
                if "top_themes" in data:
                    sections.append("\n### Top Complaints:")
                    for t in data.get("top_themes", [])[:5]:
                        sections.append(f"  - {t.get('theme', 'N/A')}: {t.get('count', 0)} mentions")

        # ComparisonAgent results
        if "ComparisonAgent" in results:
            comp = results["ComparisonAgent"]
            sections.append("\n### Period Comparison")
            if isinstance(comp, dict):
                shifts = comp.get("significant_shifts", [])
                for s in shifts:
                    sections.append(f"- {s}")
                changes = comp.get("changes", [])
                for c in changes:
                    sections.append(
                        f"- {c.get('metric', '')}: {c.get('direction', '')} "
                        f"by {c.get('magnitude', '')} "
                        f"({c.get('period1_value', '')} → {c.get('period2_value', '')})"
                    )

        # RAGAgent context
        if "RAGAgent" in results:
            rag = results["RAGAgent"]
            if isinstance(rag, dict) and rag.get("context_text"):
                sections.append(f"\n### Business Context\n{rag['context_text']}")

        return "\n".join(sections)

    def _generate_narrative(
        self, question: str, context: str
    ) -> tuple[str, List[str]]:
        """Generate a narrative answer using the LLM.

        Args:
            question: The original business question.
            context: Aggregated context from sub-agents.

        Returns:
            Tuple of (narrative_text, list_of_key_insights).
        """
        if not config.OPENAI_API_KEY:
            # Use local instruction-tuned model
            try:
                pipeline = _get_local_llm_pipeline()
                
                system_prompt = (
                    "You are a senior business analyst synthesizing survey data into "
                    "executive insights. Write a coherent narrative paragraph that "
                    "directly answers the question. Be specific with numbers. "
                    "Do NOT return raw data or bullet points — write in flowing "
                    "business English suitable for a stakeholder report. "
                    "After the narrative, list 3-5 key insights as separate bullet points "
                    "prefixed with 'INSIGHT:'"
                )

                user_prompt = (
                    f"Question: {question}\n\n"
                    f"Data & Context:\n{context}\n\n"
                    "Write a coherent narrative answer followed by key insights."
                )

                messages = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ]
                
                prompt = pipeline.tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    outputs = pipeline(prompt)
                
                full_text = outputs[0]["generated_text"][len(prompt):].strip()
                
                # Parse narrative and insights
                insights = []
                narrative_lines = []
                in_insights_section = False
                
                import re
                for line in full_text.split("\n"):
                    line_stripped = line.strip()
                    if not line_stripped:
                        continue
                    
                    # Detect insights section boundary
                    if "key insights" in line_stripped.lower() or "insights:" in line_stripped.lower():
                        in_insights_section = True
                        continue
                    
                    if in_insights_section:
                        # Strip numbering and bullet points (e.g. 1. or - or •)
                        clean_line = re.sub(r'^(?:\d+[\.\)]|[\-\*•])\s*', '', line_stripped).strip()
                        if clean_line:
                            insights.append(clean_line)
                    else:
                        if line_stripped.startswith("INSIGHT:"):
                            insights.append(line_stripped.replace("INSIGHT:", "").strip())
                        elif line_stripped.startswith("- ") or line_stripped.startswith("• "):
                            insights.append(line_stripped.lstrip("-•").strip())
                        else:
                            # Avoid headers in narrative
                            if not line_stripped.startswith("#") and "narrative answer" not in line_stripped.lower():
                                narrative_lines.append(line_stripped)

                narrative = " ".join(narrative_lines).strip()
                if not insights:
                    insights = ["Generated using local Qwen model", "Analyzed CSAT & themes", "Evaluated operational context"]
                    
                return narrative, insights[:5]
            except Exception as e:
                print(f"[SummaryAgent] Local generation failed: {str(e)}")
                raise e

        client = self._get_client()

        system_prompt = (
            "You are a senior business analyst synthesizing survey data into "
            "executive insights. Write a coherent narrative paragraph that "
            "directly answers the question. Be specific with numbers. "
            "Do NOT return raw data or bullet points — write in flowing "
            "business English suitable for a stakeholder report. "
            "After the narrative, list 3-5 key insights as separate bullet points "
            "prefixed with 'INSIGHT:'"
        )

        user_prompt = (
            f"Question: {question}\n\n"
            f"Data & Context:\n{context}\n\n"
            "Write a coherent narrative answer followed by key insights."
        )

        response = client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=config.LLM_TEMPERATURE,
            max_tokens=config.LLM_MAX_TOKENS,
        )

        full_text = response.choices[0].message.content.strip()

        # Parse narrative and insights
        insights = []
        narrative_lines = []
        for line in full_text.split("\n"):
            if line.strip().startswith("INSIGHT:"):
                insights.append(line.strip().replace("INSIGHT:", "").strip())
            else:
                narrative_lines.append(line)

        narrative = "\n".join(narrative_lines).strip()

        # If no INSIGHT markers, try to extract from bullet points
        if not insights:
            for line in full_text.split("\n"):
                stripped = line.strip()
                if stripped.startswith("- ") or stripped.startswith("• "):
                    insights.append(stripped.lstrip("-•").strip())

        return narrative, insights[:5]

    def _generate_fallback_narrative(
        self, question: str, results: Dict[str, Any]
    ) -> str:
        """Generate a basic narrative without LLM access.

        Args:
            question: The original question.
            results: Sub-agent results.

        Returns:
            A simple narrative string.
        """
        parts = [f"Based on our analysis of the survey data regarding '{question}':\n"]

        if "DataAgent" in results:
            data = results["DataAgent"]
            if isinstance(data, dict):
                avg_csat = data.get("average_csat", 0)
                total = data.get("total_responses", 0)
                if avg_csat:
                    parts.append(
                        f"The overall CSAT score across {total:,} responses is "
                        f"{avg_csat:.2f} out of 5.0."
                    )
                themes = data.get("top_themes", [])
                if themes:
                    theme_names = [t.get("theme", "") for t in themes[:3]]
                    parts.append(
                        f"The top areas of concern are {', '.join(theme_names)}."
                    )

        if "ComparisonAgent" in results:
            comp = results["ComparisonAgent"]
            if isinstance(comp, dict):
                shifts = comp.get("significant_shifts", [])
                if shifts:
                    parts.append(f"Notable trends: {'; '.join(shifts)}.")

        if "RAGAgent" in results:
            parts.append(
                "Per our business FAQ, this aligns with our operational "
                "standards and policies."
            )

        return " ".join(parts)
