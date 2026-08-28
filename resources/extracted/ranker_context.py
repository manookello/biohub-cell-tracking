def _ranker_norm_name(value: str) -> str:
    return re.sub(r'[^a-z0-9]+', '_', str(value).strip().lower()).strip('_')


def _ranker_context(
    nodes_by_id: dict[int, dict[str, object]],
    raw_edges: list[dict[str, object]],
) -> dict[str, object]:
    in_degree: dict[int, int] = {}
    out_degree: dict[int, int] = {}
    best_next_prob: dict[int, float] = {}
    for edge in raw_edges:
        source_id = int(edge['source_id'])
        target_id = int(edge['target_id'])
        out_degree[source_id] = out_degree.get(source_id, 0) + 1
        in_degree[target_id] = in_degree.get(target_id, 0) + 1
        value = edge.get('edge_prob')
        try:
            prob = float(value)
        except (TypeError, ValueError):
            prob = 0.0
        if np.isfinite(prob):
            if prob < 0.0 or prob > 1.0:
                prob = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, prob))))
            best_next_prob[source_id] = max(best_next_prob.get(source_id, 0.0), float(np.clip(prob, 0.0, 1.0)))
    ids_by_t: dict[int, list[int]] = {}
    for node_id, node in nodes_by_id.items():
        ids_by_t.setdefault(int(node['t']), []).append(node_id)
    position_um = {node_id: _position_um(node) for node_id, node in nodes_by_id.items()}
    density_7um: dict[int, float] = {}
    for t, ids in ids_by_t.items():
        if not ids:
            continue
        points = np.stack([position_um[node_id] for node_id in ids], axis=0)
        tree = cKDTree(points)
        counts = tree.query_ball_point(points, r=7.0, return_length=True)
        for node_id, count in zip(ids, counts):
            density_7um[node_id] = float(max(0, int(count) - 1))
    max_t = max((int(node['t']) for node in nodes_by_id.values()), default=1)
    max_frame_size = max((len(ids) for ids in ids_by_t.values()), default=1)
    return {
        'in_degree': in_degree,
        'out_degree': out_degree,
        'best_next_prob': best_next_prob,
        'ids_by_t': ids_by_t,
        'position_um': position_um,
        'density_7um': density_7um,
        'max_t': max(1, max_t),
        'max_frame_size': max(1, max_frame_size),
    }

def _ranker_aliases(
    source_id: int,
    target_id: int,
    raw_distance_um: float,
    motion_distance_um: float,
    primary_prob: float,
    has_learned_edge: bool,
    candidate_rank_dist: int,
    candidate_count: int,
    predicted_position_um: np.ndarray,
    context: dict[str, object],
) -> dict[str, float]:
    source = nodes_by_id_global_for_ranker[source_id]
    target = nodes_by_id_global_for_ranker[target_id]
    source_pos = context['position_um'][source_id]
    target_pos = context['position_um'][target_id]
    delta_um = target_pos - source_pos
    velocity_um = predicted_position_um - source_pos
    source_frame_count = len(context['ids_by_t'].get(int(source['t']), []))
    target_frame_count = len(context['ids_by_t'].get(int(target['t']), []))
    edge_xy_um = float(np.linalg.norm(delta_um[1:]))
    t_norm = float(source['t']) / float(context['max_t'])
    return _ranker_feature_aliases_from_semantics(
        edge_prob=float(primary_prob),
        has_learned_edge=float(bool(has_learned_edge)),
        source_in_degree=float(context['in_degree'].get(source_id, 0)),
        source_out_degree=float(context['out_degree'].get(source_id, 0)),
        target_in_degree=float(context['in_degree'].get(target_id, 0)),
        target_out_degree=float(context['out_degree'].get(target_id, 0)),
        source_frame_count=float(source_frame_count),
        target_frame_count=float(target_frame_count),
        source_density_7um=float(context['density_7um'].get(source_id, 0.0)),
        target_density_7um=float(context['density_7um'].get(target_id, 0.0)),
        candidate_rank_dist=float(candidate_rank_dist),
        candidate_count=float(candidate_count),
        edge_dz_um=float(delta_um[0]),
        edge_dy_um=float(delta_um[1]),
        edge_dx_um=float(delta_um[2]),
        edge_dist_um=float(raw_distance_um),
        edge_xy_um=edge_xy_um,
        edge_abs_z_um=abs(float(delta_um[0])),
        motion_dist_um=float(motion_distance_um),
        motion_gain_um=float(raw_distance_um - motion_distance_um),
        source_has_prev=float(context['in_degree'].get(source_id, 0) > 0),
        target_has_next=float(context['out_degree'].get(target_id, 0) > 0),
        target_best_next_prob=float(context['best_next_prob'].get(target_id, 0.0)),
        t_norm=t_norm,
        velocity_um=float(np.linalg.norm(velocity_um)),
    )

def _ranker_matrix(records: list[dict[str, object]]) -> np.ndarray:
    alias_rows = [_ranker_aliases(**record) for record in records]
    return _ranker_matrix_from_alias_rows(alias_rows, LOCAL_ASSOCIATION_RANKER.feature_names)

def motion_relink_edges(
    nodes_by_id: dict[int, dict[str, object]],
    stats: dict[str, int],
    learned_edge_probs: dict[tuple[int, int], float] | None = None,
    raw_edges_for_context: list[dict[str, object]] | None = None,
) -> list[dict[str, object]]:
    if not OUTPUT_MOTION_RELINK or not nodes_by_id:
        return []
    if LOCAL_ASSOCIATION_RANKER is None:
        raise RuntimeError('Local association ranker was not loaded during preflight.')

    learned_edge_probs = learned_edge_probs or {}
    raw_edges_for_context = raw_edges_for_context or []
    global nodes_by_id_global_for_ranker
    nodes_by_id_global_for_ranker = nodes_by_id
    ranker_context = _ranker_context(nodes_by_id, raw_edges_for_context)

    def learned_prob(source_id: int, target_id: int) -> float:
        value = learned_edge_probs.get((source_id, target_id), 0.0)
        try:
            value = float(value)
        except (TypeError, ValueError):
            return 0.0
        if not np.isfinite(value):
            return 0.0
        if value < 0.0 or value > 1.0:
            value = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, value))))
        return float(np.clip(value, 0.0, 1.0))

    ids_by_t: dict[int, list[int]] = {}
    for node_id, node in nodes_by_id.items():
        ids_by_t.setdefault(int(node['t']), []).append(node_id)
    for ids in ids_by_t.values():
        ids.sort()

