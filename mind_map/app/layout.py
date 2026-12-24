from typing import List, Dict, Any

def compute_tree_positions(nodes: List[Dict[str, Any]]) -> Dict[str, Any]:
    
    children_map: Dict[str, List[Dict[str, Any]]] = {}
    root_id = None

    for node in nodes:
        parent_id = node.get("parentId")
        if not parent_id:
            root_id = node["id"]
        else:
            children_map.setdefault(parent_id, []).append(node)

    if not root_id and nodes:
        root_id = nodes[0]["id"]
  
    positions = {}
    y_counter = [0]

    def assign_coordinates(current_id: str, depth: int) -> float:
        children = children_map.get(current_id, [])
        x = depth * 240
        
        if not children:
            y = y_counter[0]
            y_counter[0] += 100
        else:
            child_y_positions = [assign_coordinates(child["id"], depth + 1) for child in children]
            y = sum(child_y_positions) / len(child_y_positions)

        positions[current_id] = {"x": x, "y": y}
        return y

    assign_coordinates(root_id, depth=0)

    formatted_nodes = []
    formatted_edges = []

    for node in nodes:
        n_id = node["id"]
        pos = positions.get(n_id, {"x": 0, "y": 0})
        
        formatted_nodes.append({
            "id": n_id,
            "data": {
                "label": node["label"],
                "description": node["description"]
            },
            "position": pos,
            "type": "default"
        })

        if node.get("parentId"):
            formatted_edges.append({
                "id": f"e-{node['parentId']}-{n_id}",
                "source": node["parentId"],
                "target": n_id,
                "animated": True
            })

    return {"nodes": formatted_nodes, "edges": formatted_edges}