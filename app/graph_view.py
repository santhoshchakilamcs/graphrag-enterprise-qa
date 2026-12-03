"""Turn graph traversals into small, drawable subgraphs for the website.

The QA engine (src/graphrag_enterprise_qa/qa.py) returns an answer and
evidence lines. This module re-walks the same relations from the same
seed entity so the website can draw the part of the graph the answer
came from. It never changes the answer: it only reads the graph.

Each walk is capped per hop so a shipper with 326 orders still draws
as a readable picture; the response says how many nodes were hidden.
"""

from __future__ import annotations

from collections import Counter

import networkx as nx

from graphrag_enterprise_qa.data import Indexes
from graphrag_enterprise_qa.graph_build import EDGE_TYPES, NODE_TYPES

MAX_PER_HOP = 14

# intent -> (seed, [(direction, relation), ...])
# seed is "entity:<type>" (the entity named in the question) or
# "answer:<NodeType>" (the node the answer names, for "which X ..." questions).
WALKS: dict[str, tuple[str, list[tuple[str, str]]]] = {
    "supplier_most_products_in_category": ("entity:category", [("in", "IN_CATEGORY"), ("out", "SUPPLIED_BY")]),
    "revenue_category": ("entity:category", [("in", "IN_CATEGORY")]),
    "list_products_category": ("entity:category", [("in", "IN_CATEGORY")]),
    "supplier_of_product": ("entity:product", [("out", "SUPPLIED_BY")]),
    "count_products_supplier": ("entity:supplier", [("in", "SUPPLIED_BY")]),
    "revenue_supplier": ("entity:supplier", [("in", "SUPPLIED_BY")]),
    "count_orders_customer": ("entity:customer", [("out", "PLACED")]),
    "revenue_customer": ("entity:customer", [("out", "PLACED")]),
    "count_orders_shipper": ("entity:shipper", [("in", "SHIPPED_BY")]),
    "freight_shipper": ("entity:shipper", [("in", "SHIPPED_BY")]),
    "revenue_product": ("entity:product", [("in", "CONTAINS")]),
    "employee_most_orders": ("answer:Employee", [("in", "MANAGED_BY")]),
    "top_customer_orders": ("answer:Customer", [("out", "PLACED")]),
    "top_customer_revenue": ("answer:Customer", [("out", "PLACED")]),
    "top_product_revenue": ("answer:Product", [("in", "CONTAINS")]),
    "category_most_products": ("answer:Category", [("in", "IN_CATEGORY")]),
    "supplier_most_products": ("answer:Supplier", [("in", "SUPPLIED_BY")]),
}

_ENTITY_INDEX = {
    "category": ("Category", "categories"),
    "product": ("Product", "products"),
    "supplier": ("Supplier", "suppliers"),
    "customer": ("Customer", "customers"),
    "shipper": ("Shipper", "shippers"),
    "employee": ("Employee", "employees"),
}


def node_key(node: tuple) -> str:
    """Stable string id for a (type, id) node, safe for JSON and URLs."""
    return f"{node[0]}:{node[1]}"


def parse_key(key: str, g: nx.MultiDiGraph) -> tuple | None:
    """Inverse of node_key; returns None if the node is not in the graph."""
    node_type, _, raw = key.partition(":")
    for candidate in ((node_type, raw),) + (((node_type, int(raw)),) if raw.lstrip("-").isdigit() else ()):
        if candidate in g:
            return candidate
    return None


def _label(g: nx.MultiDiGraph, node: tuple) -> str:
    return str(g.nodes[node].get("name", node[1]))


def _neighbors(g: nx.MultiDiGraph, node: tuple, direction: str, relation: str) -> list[tuple]:
    if direction == "in":
        found = [u for u, _, d in g.in_edges(node, data=True) if d.get("relation") == relation]
    else:
        found = [v for _, v, d in g.out_edges(node, data=True) if d.get("relation") == relation]
    return list(dict.fromkeys(found))  # dedupe (an order can contain a product once per line)


def _resolve_seed(seed: str, parsed: dict, answer: str, g: nx.MultiDiGraph, idx: Indexes) -> tuple | None:
    kind, _, target = seed.partition(":")
    if kind == "entity":
        names = parsed["entities"].get(target) or []
        if not names:
            return None
        node_type, attr = _ENTITY_INDEX[target]
        ident = getattr(idx, attr).get(names[0])
        return (node_type, ident) if ident is not None else None
    for node, data in g.nodes(data=True):
        if data["type"] == target and str(data.get("name")) == answer:
            return node
    return None


def _answer_names(answer: str) -> set[str]:
    return {answer} | {part.strip() for part in answer.split(", ")}


def _serialize(g, nodes_by_layer, edges, hidden, highlight_names, seed):
    nodes = []
    for layer, layer_nodes in enumerate(nodes_by_layer):
        for node in layer_nodes:
            data = g.nodes[node]
            nodes.append(
                {
                    "id": node_key(node),
                    "label": _label(g, node),
                    "type": data["type"],
                    "layer": layer,
                    "seed": node == seed,
                    "highlight": _label(g, node) in highlight_names,
                }
            )
    return {
        "nodes": nodes,
        "edges": [{"source": node_key(u), "target": node_key(v), "relation": r} for u, v, r in edges],
        "hidden": hidden,
    }


def walk_subgraph(
    g: nx.MultiDiGraph,
    seed: tuple,
    hops: list[tuple[str, str]],
    years: list[int] | None = None,
    highlight_names: set[str] | None = None,
    cap: int = MAX_PER_HOP,
) -> dict:
    """Walk `hops` from `seed`, capping each layer, and return nodes/edges."""
    layers: list[list[tuple]] = [[seed]]
    edges: list[tuple[tuple, tuple, str]] = []
    hidden: list[dict] = []
    frontier = [seed]
    for direction, relation in hops:
        reached: dict[tuple, None] = {}
        for node in frontier:
            for nbr in _neighbors(g, node, direction, relation):
                if years and g.nodes[nbr]["type"] == "Order" and g.nodes[nbr].get("year") not in years:
                    continue
                reached.setdefault(nbr, None)
                src, dst = (nbr, node) if direction == "in" else (node, nbr)
                edges.append((src, dst, relation))
        reached_list = list(reached)
        # Keep highlighted (answer) nodes visible even when the layer is capped.
        if highlight_names:
            reached_list.sort(key=lambda n: _label(g, n) not in highlight_names)
        kept = reached_list[:cap]
        if len(reached_list) > len(kept):
            node_type = g.nodes[reached_list[0]]["type"]
            hidden.append({"layer": len(layers), "type": node_type, "shown": len(kept), "total": len(reached_list)})
        layers.append(kept)
        frontier = kept
    # Drop edges whose endpoints were capped away.
    visible = {n for layer in layers for n in layer}
    edges = list(dict.fromkeys(e for e in edges if e[0] in visible and e[1] in visible))
    return _serialize(g, layers, edges, hidden, highlight_names or set(), seed)


def answer_subgraph(parsed: dict, answer: str, g: nx.MultiDiGraph, idx: Indexes) -> dict | None:
    """The subgraph behind an answer, or None when the intent has no walk."""
    walk = WALKS.get(parsed.get("intent"))
    if walk is None:
        return None
    seed_spec, hops = walk
    seed = _resolve_seed(seed_spec, parsed, answer, g, idx)
    if seed is None:
        return None
    return walk_subgraph(g, seed, hops, years=parsed.get("years"), highlight_names=_answer_names(answer))


def neighborhood(g: nx.MultiDiGraph, node: tuple, cap: int = 8) -> dict:
    """One hop over every relation, for the entity explorer."""
    layers = [[node]]
    ring: list[tuple] = []
    edges: list[tuple[tuple, tuple, str]] = []
    hidden: list[dict] = []
    relations: list[dict] = []
    for relation in EDGE_TYPES:
        for direction in ("out", "in"):
            nbrs = _neighbors(g, node, direction, relation)
            if not nbrs:
                continue
            kept = nbrs[:cap]
            relations.append(
                {
                    "relation": relation,
                    "direction": direction,
                    "type": g.nodes[nbrs[0]]["type"],
                    "total": len(nbrs),
                    "items": [{"id": node_key(n), "label": _label(g, n)} for n in nbrs[:50]],
                }
            )
            if len(nbrs) > cap:
                hidden.append({"layer": 1, "type": g.nodes[nbrs[0]]["type"], "shown": cap, "total": len(nbrs)})
            for n in kept:
                ring.append(n)
                edges.append((node, n, relation) if direction == "out" else (n, node, relation))
    layers.append(list(dict.fromkeys(ring)))
    view = _serialize(g, layers, edges, hidden, set(), node)
    view["relations"] = relations
    return view


def node_details(g: nx.MultiDiGraph, node: tuple) -> dict:
    data = g.nodes[node]
    attrs = {k: v for k, v in data.items() if k not in ("type", "name")}
    return {"id": node_key(node), "type": data["type"], "label": _label(g, node), "attributes": attrs}


def search_entities(g: nx.MultiDiGraph, query: str, limit: int = 12) -> list[dict]:
    """Case-insensitive name search; prefix matches rank first. Orders excluded."""
    q = query.strip().lower()
    if not q:
        return []
    hits = []
    for node, data in g.nodes(data=True):
        if data["type"] == "Order":
            continue
        name = str(data.get("name", ""))
        pos = name.lower().find(q)
        if pos == -1:
            continue
        hits.append((pos != 0, len(name), name, node, data["type"]))
    hits.sort()
    return [{"id": node_key(n), "label": name, "type": t} for _, _, name, n, t in hits[:limit]]


def schema_counts(g: nx.MultiDiGraph) -> dict:
    nodes = Counter(d["type"] for _, d in g.nodes(data=True))
    edges = Counter(d["relation"] for _, _, d in g.edges(data=True))
    return {
        "nodes": [{"type": t, "count": nodes[t]} for t in NODE_TYPES],
        "edges": [{"relation": r, "count": edges[r]} for r in EDGE_TYPES],
    }


# --- documents mode -------------------------------------------------------------

DOCS_MAX_ENTITIES = 12


def docs_subgraph(g: nx.MultiDiGraph, evidence_ids: list[str], citation: str | None, answer: str) -> dict | None:
    """Document -> evidence Chunks -> Entities the cited chunk mentions.

    Layer 0 holds the document(s) the evidence came from, layer 1 the
    ranked evidence chunks (the cited one highlighted), layer 2 the
    entities the cited chunk mentions, so shared entities show how
    the graph rerank links chunks. Read-only, like the CSV views.
    """
    chunks = [("Chunk", cid) for cid in evidence_ids if ("Chunk", cid) in g]
    if not chunks:
        return None
    docs = list(dict.fromkeys(("Document", g.nodes[c]["doc"]) for c in chunks))
    focus = ("Chunk", citation) if citation and ("Chunk", citation) in g else chunks[0]
    mentions: dict[tuple, int] = {}
    for _, ent, d in g.out_edges(focus, data=True):
        if d.get("relation") == "MENTIONS":
            mentions[ent] = mentions.get(ent, 0) + int(d.get("count", 1))
    answer_l = answer.lower()
    ranked = sorted(mentions, key=lambda e: (str(e[1]).lower() not in answer_l and answer_l not in str(e[1]).lower(), -mentions[e], str(e[1])))
    entities = ranked[:DOCS_MAX_ENTITIES]
    hidden = []
    if len(mentions) > len(entities):
        hidden.append({"layer": 2, "type": "Entity", "shown": len(entities), "total": len(mentions)})

    edges = [(("Document", g.nodes[c]["doc"]), c, "CONTAINS") for c in chunks]
    ent_set = set(entities)
    for c in chunks:
        for _, ent, d in g.out_edges(c, data=True):
            if d.get("relation") == "MENTIONS" and ent in ent_set:
                edges.append((c, ent, "MENTIONS"))
    edges = list(dict.fromkeys(edges))

    def highlighted(node: tuple) -> bool:
        if node == focus and citation:
            return True
        return node[0] == "Entity" and str(node[1]).lower() == answer_l

    nodes = []
    for layer, layer_nodes in enumerate([docs, chunks, entities]):
        for node in layer_nodes:
            nodes.append({
                "id": node_key(node),
                "label": str(g.nodes[node].get("name", node[1])),
                "type": g.nodes[node]["type"],
                "layer": layer,
                "seed": layer == 0,
                "highlight": highlighted(node),
            })
    return {
        "nodes": nodes,
        "edges": [{"source": node_key(u), "target": node_key(v), "relation": r} for u, v, r in edges],
        "hidden": hidden,
    }
