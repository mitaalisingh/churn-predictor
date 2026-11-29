from src.predict import predict_churn
from src.timing import timed
from src.search import (
    EmbeddingSearch, Reranker, best_chunk_per_document, build_chunks, load_documents,
)

# Settings picked on the dev questions (see README). A question whose best chunk
# scores below MIN_RELEVANCE is treated as "nothing relevant in the playbook".
# 0.22 sits between the lowest on-topic dev score (0.265) and the highest
# off-topic score (0.171).
MIN_RELEVANCE = 0.22
CHUNK_SIZE = 800
CANDIDATE_POOL = 10
DOCUMENTS_RETURNED = 3
MAX_QUERY_CHARS = 500


class PlaybookSearch:
    """Embedding search, then cross-encoder rerank, one passage per document."""

    def __init__(self):
        self.chunks = build_chunks(load_documents(), CHUNK_SIZE)
        self.embedding = EmbeddingSearch(self.chunks)
        self.reranker = Reranker(self.chunks)

    def __call__(self, query):
        with timed("search"):
            candidates = self.embedding.search(query, CANDIDATE_POOL)
        if candidates[0][1] < MIN_RELEVANCE:
            return {"results": [], "note": "nothing relevant in the playbook"}
        with timed("rerank"):
            ranked = self.reranker.rerank(query, candidates, CANDIDATE_POOL)
        best = best_chunk_per_document(ranked, self.chunks)[:DOCUMENTS_RETURNED]
        return {"results": [{"document": doc, "passage": self.chunks[i]["text"]} for doc, _, i in best]}


class Dispatcher:
    """Runs the tools the model asks for.

    It rejects unknown tool names and bad arguments, and it never raises:
    every problem comes back as {"error": "..."} so the model can read it.
    """

    def __init__(self, bundle, search_fn):
        self.bundle = bundle
        self.search_fn = search_fn
        # For each tool: the argument names it needs and the type of each.
        self._arguments = {
            "predict_churn": {"customer": dict},
            "search_playbook": {"query": str},
        }
        self.declarations = self._build_declarations()

    def call(self, name, args):
        if name not in self._arguments:
            return {"error": f"unknown tool {name!r}; available tools: {sorted(self._arguments)}"}
        args = {} if args is None else args
        problems = self._check_arguments(name, args)
        if problems:
            return {"error": "; ".join(problems)}
        try:
            if name == "predict_churn":
                return {"result": predict_churn(self.bundle, args["customer"])}
            return {"result": self.search_fn(args["query"])}
        except ValueError as problem:
            return {"error": str(problem)}

    def _check_arguments(self, name, args):
        if not isinstance(args, dict):
            return ["arguments must be an object"]
        expected = self._arguments[name]
        problems = []
        for argument, kind in expected.items():
            if argument not in args:
                problems.append(f"missing argument {argument!r}")
            elif not isinstance(args[argument], kind):
                problems.append(f"argument {argument!r} must be of type {kind.__name__}")
        problems += [f"unknown argument {a!r}" for a in args if a not in expected]
        if not problems and name == "search_playbook":
            query = args["query"].strip()
            if not query or len(query) > MAX_QUERY_CHARS:
                problems.append(f"query must be 1 to {MAX_QUERY_CHARS} characters")
        return problems

    def _build_declarations(self):
        """Tool descriptions in the format the Gemini function-calling API expects."""
        properties = {}
        for column in self.bundle["feature_columns"]:
            if column in self.bundle["categorical_values"]:
                properties[column] = {"type": "string", "enum": self.bundle["categorical_values"][column]}
            else:
                low, high = self.bundle["numeric_ranges"][column]
                properties[column] = {"type": "number", "description": f"between {low} and {high}"}
        return [
            {
                "name": "predict_churn",
                "description": (
                    "Get the churn risk level (high or low) and the main factors raising the risk "
                    "for ONE customer. Needs every column listed. For the retention agent only."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "customer": {
                            "type": "object",
                            "properties": properties,
                            "required": list(properties),
                        }
                    },
                    "required": ["customer"],
                },
            },
            {
                "name": "search_playbook",
                "description": "Search the retention playbook. Returns passages with their document names.",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string", "description": "what to look up"}},
                    "required": ["query"],
                },
            },
        ]
