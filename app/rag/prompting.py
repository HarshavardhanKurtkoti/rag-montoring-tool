import os
import glob
import yaml
from typing import Dict, Any, List, Tuple, Optional
from app.observability.models import RerankedChunk, RetrievedChunk


class PromptManager:
    """
    Manages versioned YAML prompts and context construction for the RAG pipeline.
    """

    def __init__(self, prompts_dir: str = "app/config/prompts"):
        self.prompts_dir = prompts_dir
        self.prompts: Dict[str, Dict[str, Any]] = {}
        self._load_prompts()

    def _load_prompts(self) -> None:
        if not os.path.exists(self.prompts_dir):
            return

        yaml_files = glob.glob(os.path.join(self.prompts_dir, "*.yaml")) + glob.glob(
            os.path.join(self.prompts_dir, "*.yml")
        )
        for filepath in yaml_files:
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    data = yaml.safe_load(f)
                    version = data.get("version", os.path.splitext(os.path.basename(filepath))[0])
                    self.prompts[version] = data
            except Exception:
                pass

    def get_prompt_version(self, version: str = "answer_v2") -> Dict[str, Any]:
        if version not in self.prompts:
            self._load_prompts()
        if version not in self.prompts:
            # Fallback default
            return {
                "version": version,
                "system_template": "You are a helpful AI assistant. Answer strictly from context.",
                "user_template": "Context:\n{context}\n\nQuestion:\n{query}\n\nAnswer:",
                "metadata": {"requires_citations": True}
            }
        return self.prompts[version]

    def list_available_versions(self) -> List[str]:
        self._load_prompts()
        return sorted(list(self.prompts.keys()))

    def format_context(self, chunks: List[Any]) -> str:
        """Format chunks into structured document context blocks with IDs."""
        if not chunks:
            return "No relevant context found."

        context_blocks = []
        for c in chunks:
            chunk_id = getattr(c, "chunk_id", "unknown")
            text = getattr(c, "text", "")
            title = c.metadata.get("title", "") if hasattr(c, "metadata") and c.metadata else ""
            header = f"[Doc: {chunk_id}]" + (f" ({title})" if title else "")
            context_blocks.append(f"{header}\n{text}")

        return "\n\n".join(context_blocks)

    def render_prompt(
        self,
        query: str,
        chunks: List[Any],
        version: str = "answer_v2"
    ) -> Tuple[str, str, Dict[str, Any]]:
        """
        Renders (system_prompt, user_prompt, prompt_metadata).
        """
        prompt_config = self.get_prompt_version(version)
        context_str = self.format_context(chunks)

        system_tmpl = prompt_config.get("system_template", "")
        user_tmpl = prompt_config.get("user_template", "{context}\n{query}")

        rendered_system = system_tmpl.strip()
        rendered_user = user_tmpl.format(context=context_str, query=query).strip()

        return rendered_system, rendered_user, prompt_config


# Global prompt manager instance
prompt_manager = PromptManager()
