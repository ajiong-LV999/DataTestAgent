"""Lineage DAG engine supporting upstream/downstream traversal, sibling correlation, and LCA clustering."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import networkx as nx
import yaml

from datascope.core.config import get_settings
from datascope.core.models import LayerId


@dataclass(frozen=True)
class FeatureMeta:
    id: str
    name: str
    aliases: tuple[str, ...]
    container: str
    owner_team: str
    upstream_carbon: tuple[str, ...]
    web_tables: tuple[dict[str, str], ...]


@dataclass(frozen=True)
class CarbonMeta:
    id: str
    name: str
    spark_job: str
    owner_team: str


@dataclass(frozen=True)
class SiteMeta:
    id: str
    region: str
    tier: str
    baseline_hourly_rows: int


@dataclass(frozen=True)
class MetricMeta:
    id: str
    name: str
    aliases: tuple[str, ...]
    carbon_table: str
    carbon_column: str
    spark_formula: str
    hadoop_field: str
    sig_ie_tag: str
    nms_ie_group: str
    web_columns: tuple[dict[str, str], ...]


class LineageEngine:
    """Directed Acyclic Graph (DAG) over the 6-layer big-data pipeline."""

    def __init__(self, config_path: Path | None = None) -> None:
        path = config_path or get_settings().lineage_path
        with path.open("r", encoding="utf-8") as f:
            self.raw: dict[str, Any] = yaml.safe_load(f)

        self.graph = nx.DiGraph()
        self.sites: dict[str, SiteMeta] = {}
        self.features: dict[str, FeatureMeta] = {}
        self.carbon_tables: dict[str, CarbonMeta] = {}
        self.metrics: dict[str, MetricMeta] = {}
        self.table_to_feature: dict[str, str] = {}
        self.table_meta: dict[str, dict[str, Any]] = {}
        self.layer_owners: dict[str, str] = {}

        self._build_graph()

    def _build_graph(self) -> None:
        for layer in self.raw["layers"]:
            self.layer_owners[layer["id"]] = layer["owner_team"]

        for s in self.raw["sites"]:
            self.sites[s["id"]] = SiteMeta(**s)

        for comp in self.raw["public_components"]:
            self.graph.add_node(
                comp["id"],
                kind="public_component",
                layer=comp["layer"],
                name=comp["name"],
                owner_team=comp["owner_team"],
            )
            for up in comp.get("upstream", []):
                self.graph.add_edge(up, comp["id"])

        for cd in self.raw["carbon_tables"]:
            self.carbon_tables[cd["id"]] = CarbonMeta(
                id=cd["id"],
                name=cd["name"],
                spark_job=cd["spark_job"],
                owner_team=cd["owner_team"],
            )
            self.graph.add_node(
                cd["id"],
                kind="carbon_table",
                layer=cd["layer"],
                name=cd["name"],
                spark_job=cd["spark_job"],
                owner_team=cd["owner_team"],
            )
            for up in cd.get("upstream", []):
                self.graph.add_edge(up, cd["id"])

        for feat in self.raw["features"]:
            meta = FeatureMeta(
                id=feat["id"],
                name=feat["name"],
                aliases=tuple(feat.get("aliases", [])),
                container=feat["container"],
                owner_team=feat["owner_team"],
                upstream_carbon=tuple(feat["upstream_carbon"]),
                web_tables=tuple(feat["web_tables"]),
            )
            self.features[meta.id] = meta
            self.graph.add_node(
                meta.id,
                kind="feature",
                layer=LayerId.L6_FEATURE_SERVING.value,
                name=meta.name,
                container=meta.container,
                owner_team=meta.owner_team,
            )
            for cd_id in meta.upstream_carbon:
                self.graph.add_edge(cd_id, meta.id)

            for wt in meta.web_tables:
                tname = wt["name"]
                self.table_to_feature[tname] = meta.id
                self.table_meta[tname] = {
                    **wt,
                    "feature_id": meta.id,
                    "feature_name": meta.name,
                    "owner_team": meta.owner_team,
                }
                self.graph.add_node(
                    tname,
                    kind="web_table",
                    layer=LayerId.L6_FEATURE_SERVING.value,
                    name=wt["description"],
                    granularity=wt["granularity"],
                    feature_id=meta.id,
                    owner_team=meta.owner_team,
                )
                self.graph.add_edge(meta.id, tname)

        for m in self.raw.get("metrics", []):
            mmeta = MetricMeta(
                id=m["id"],
                name=m["name"],
                aliases=tuple(m.get("aliases", [])),
                carbon_table=m["carbon_table"],
                carbon_column=m["carbon_column"],
                spark_formula=m["spark_formula"],
                hadoop_field=m["hadoop_field"],
                sig_ie_tag=m["sig_ie_tag"],
                nms_ie_group=m["nms_ie_group"],
                web_columns=tuple(m.get("web_columns", [])),
            )
            self.metrics[mmeta.id] = mmeta

    def resolve_metric(self, text: str) -> MetricMeta | None:
        """Match natural language mention to a MetricMeta via column-level lineage."""
        lowered = text.lower()
        candidates: list[tuple[int, MetricMeta]] = []
        for m in self.metrics.values():
            tokens = [m.id, m.name, m.carbon_column, m.hadoop_field, m.sig_ie_tag, *m.aliases]
            for tok in tokens:
                if tok.lower() in lowered:
                    candidates.append((len(tok), m))
        if not candidates:
            return None
        candidates.sort(key=lambda x: x[0], reverse=True)
        return candidates[0][1]

    def get_metric_siblings(self, metric_id: str, exclude_feature_id: str | None = None) -> list[dict[str, str]]:
        """Return all web (feature, table, column) consumers sharing the exact same upstream metric column."""
        m = self.metrics.get(metric_id)
        if not m:
            return []
        return [
            wc for wc in m.web_columns if exclude_feature_id is None or wc["feature_id"] != exclude_feature_id
        ]

    def get_metrics_for_table(self, table_name: str) -> list[MetricMeta]:
        return [
            m for m in self.metrics.values() if any(wc["table"] == table_name for wc in m.web_columns)
        ]

    def get_metric_impact(self, metric_id: str) -> dict[str, list[str]]:
        """Compute exact column-level blast radius (only features/tables using this metric!)."""
        m = self.metrics.get(metric_id)
        if not m:
            return {"features": [], "tables": [], "metrics": []}
        return {
            "features": sorted({wc["feature_id"] for wc in m.web_columns}),
            "tables": sorted({wc["table"] for wc in m.web_columns}),
            "metrics": [m.id],
        }

    def resolve_feature_or_table(
        self, text: str, granularity_hint: str | None = None
    ) -> tuple[FeatureMeta | None, str | None]:
        """Match natural language mention to (FeatureMeta, preferred_web_table)."""
        lowered = text.lower()

        # 1. Exact web table name match takes highest priority
        for tname, fid in self.table_to_feature.items():
            if tname.lower() in lowered:
                return self.features[fid], tname

        # 2. Match feature ID, name, or aliases (longest match first)
        candidates: list[tuple[int, FeatureMeta]] = []
        for feat in self.features.values():
            tokens = [feat.id, feat.name, *feat.aliases]
            for tok in tokens:
                if tok.lower() in lowered:
                    candidates.append((len(tok), feat))
        if not candidates:
            return None, None

        candidates.sort(key=lambda x: x[0], reverse=True)
        chosen = candidates[0][1]

        # Choose table matching requested granularity, fallback to first table
        if granularity_hint:
            for wt in chosen.web_tables:
                if wt["granularity"] == granularity_hint:
                    return chosen, wt["name"]
        return chosen, chosen.web_tables[0]["name"]

    def get_upstream_chain(self, node_id: str) -> list[dict[str, Any]]:
        """Return topological upstream lineage nodes from L1 -> node_id."""
        if node_id not in self.graph:
            return []
        ancestors = nx.ancestors(self.graph, node_id) | {node_id}
        sub = self.graph.subgraph(ancestors)
        ordered = list(nx.topological_sort(sub))
        return [{"id": n, **self.graph.nodes[n]} for n in ordered]

    def get_downstream_impact(self, component_id: str) -> dict[str, list[str]]:
        """Compute blast radius (affected features & web tables) of a component."""
        if component_id not in self.graph:
            return {"features": [], "tables": []}
        descendants = nx.descendants(self.graph, component_id) | {component_id}
        affected_features = sorted(
            n for n in descendants if self.graph.nodes[n].get("kind") == "feature"
        )
        affected_tables = sorted(
            n for n in descendants if self.graph.nodes[n].get("kind") == "web_table"
        )
        return {"features": affected_features, "tables": affected_tables}

    def get_sibling_features(self, feature_id: str) -> list[dict[str, Any]]:
        """Find sibling features sharing at least one CarbonData upstream table."""
        if feature_id not in self.features:
            return []
        target_carbons = set(self.features[feature_id].upstream_carbon)
        siblings: list[dict[str, Any]] = []
        for fid, fmeta in self.features.items():
            if fid == feature_id:
                continue
            shared = sorted(target_carbons & set(fmeta.upstream_carbon))
            if shared:
                siblings.append(
                    {
                        "feature_id": fid,
                        "feature_name": fmeta.name,
                        "shared_carbon_tables": shared,
                        "web_tables": [wt["name"] for wt in fmeta.web_tables],
                    }
                )
        return siblings

    def get_features_for_carbon(self, carbon_id: str) -> list[str]:
        return [fid for fid, f in self.features.items() if carbon_id in f.upstream_carbon]

    def get_owner_team(self, component_or_layer: str) -> str:
        if component_or_layer in self.graph:
            return self.graph.nodes[component_or_layer].get("owner_team", "DataPlatform-值班团队")
        if component_or_layer in self.layer_owners:
            return self.layer_owners[component_or_layer]
        return "DataPlatform-值班团队"

    def cluster_anomalous_tables(self, anomalous_tables: list[str]) -> list[dict[str, Any]]:
        """
        Group anomalous Web tables by shared lineage for Alert Convergence.

        Logic:
        1. Map each anomalous table to its feature and upstream CarbonData tables.
        2. If ALL features depending on a CarbonData table `C` are anomalous, group them under `C`.
        3. If ALL CarbonData tables are covered (or >= 2 distinct CarbonData groups cover >= 4 features),
           escalate common ancestor to `parser_hdfs_container` (public L1-L4 pipeline).
        4. Remaining isolated anomalous features stay as separate L6 clusters so compound faults
           are NEVER mistakenly merged!
        """
        if not anomalous_tables:
            return []

        anomalous_feature_tables: dict[str, list[str]] = {}
        for t in anomalous_tables:
            fid = self.table_to_feature.get(t)
            if fid:
                anomalous_feature_tables.setdefault(fid, []).append(t)

        anomalous_fids = set(anomalous_feature_tables.keys())
        assigned_fids: set[str] = set()
        clusters: list[dict[str, Any]] = []

        # Check whether all 5 features are impacted -> single public upstream cluster (L1-L4)
        if len(anomalous_fids) == len(self.features):
            return [
                {
                    "common_ancestor_id": "parser_hdfs_container",
                    "common_ancestor_layer": LayerId.L4_PARSER_HADOOP.value,
                    "features": sorted(anomalous_fids),
                    "tables": sorted(anomalous_tables),
                }
            ]

        # Check CarbonData shared ancestors where ALL dependent features of that Carbon table failed
        # Sort by number of dependent features descending to greedily find largest true shared root
        carbon_candidates = sorted(
            self.carbon_tables.keys(),
            key=lambda cid: len(self.get_features_for_carbon(cid)),
            reverse=True,
        )
        for cid in carbon_candidates:
            dep_fids = set(self.get_features_for_carbon(cid))
            # Shared CarbonData must have >= 2 features all failing to claim L5 shared root
            if len(dep_fids) >= 2 and dep_fids.issubset(anomalous_fids):
                group_fids = sorted(dep_fids - assigned_fids)
                if not group_fids:
                    continue
                group_tables = sorted(
                    t for fid in group_fids for t in anomalous_feature_tables[fid]
                )
                clusters.append(
                    {
                        "common_ancestor_id": cid,
                        "common_ancestor_layer": LayerId.L5_SPARK_CARBON.value,
                        "features": group_fids,
                        "tables": group_tables,
                    }
                )
                assigned_fids.update(group_fids)

        # Remaining unassigned features are independent (likely L6 or single-feature L5)
        for fid in sorted(anomalous_fids - assigned_fids):
            clusters.append(
                {
                    "common_ancestor_id": fid,
                    "common_ancestor_layer": LayerId.L6_FEATURE_SERVING.value,
                    "features": [fid],
                    "tables": sorted(anomalous_feature_tables[fid]),
                }
            )

        return clusters

    def export_graph_payload(self) -> dict[str, Any]:
        """Serialize lineage graph for Web UI / API visualization."""
        nodes = [{"id": n, **data} for n, data in self.graph.nodes(data=True)]
        edges = [{"source": u, "target": v} for u, v in self.graph.edges()]
        return {
            "nodes": nodes,
            "edges": edges,
            "sites": [s.__dict__ for s in self.sites.values()],
        }
