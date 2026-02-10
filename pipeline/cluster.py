from typing import List, Dict, Any, Tuple
import math

def calculate_center(primitive: Dict[str, Any]) -> Tuple[float, float]:
    """
    Calculates the geometric center of a primitive.
    """
    ptype = primitive.get("type")
    
    if ptype == "LINE":
        start = primitive["start"]
        end = primitive["end"]
        return ((start[0] + end[0]) / 2, (start[1] + end[1]) / 2)
        
    elif ptype in ["CIRCLE", "ARC"]:
        center = primitive["center"]
        return (center[0], center[1])
        
    elif ptype in ["TEXT", "MTEXT"]:
        insert = primitive["insert"]
        return (insert[0], insert[1])
        
    elif ptype == "LWPOLYLINE":
        points = primitive["points"]
        if not points:
            return (0.0, 0.0)
        
        # Simple average of points
        sum_x = sum(p[0] for p in points)
        sum_y = sum(p[1] for p in points)
        return (sum_x / len(points), sum_y / len(points))
        
    return (0.0, 0.0)

def euclidean_distance(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

def cluster_primitives(primitives: List[Dict[str, Any]], eps: float, min_samples: int) -> Dict[int, List[Dict[str, Any]]]:
    """
    Clusters primitives using a pure Python implementation of DBSCAN.
    
    Args:
        primitives: List of geometric primitives.
        eps: The maximum distance between two samples for one to be considered as in the neighborhood of the other.
        min_samples: The number of samples (or total weight) in a neighborhood for a point to be considered as a core point.
        
    Returns:
        Dict[int, List[Dict]]: A dictionary mapping cluster IDs to lists of primitives. 
                               Cluster ID -1 represents noise.
    """
    
    # 1. Pre-calculate centers for all primitives
    points = [calculate_center(p) for p in primitives]
    n = len(points)
    
    labels = [None] * n
    cluster_id = 0
    
    for i in range(n):
        if labels[i] is not None:
            continue
            
        # Find neighbors
        neighbors = _region_query(points, i, eps)
        
        if len(neighbors) < min_samples:
            labels[i] = -1 # Noise
        else:
            labels[i] = cluster_id
            _expand_cluster(points, labels, i, neighbors, cluster_id, eps, min_samples)
            cluster_id += 1
            
    # Group primitives by cluster ID
    clusters = {}
    for i, label in enumerate(labels):
        if label not in clusters:
            clusters[label] = []
        clusters[label].append(primitives[i])
        
    return clusters

def _region_query(points: List[Tuple[float, float]], point_idx: int, eps: float) -> List[int]:
    neighbors = []
    p1 = points[point_idx]
    for i, p2 in enumerate(points):
        if euclidean_distance(p1, p2) <= eps:
            neighbors.append(i)
    return neighbors

def _expand_cluster(points: List[Tuple[float, float]], labels: List[Any], point_idx: int, neighbors: List[int], cluster_id: int, eps: float, min_samples: int):
    i = 0
    while i < len(neighbors):
        neighbor_idx = neighbors[i]
        
        if labels[neighbor_idx] == -1:
            labels[neighbor_idx] = cluster_id
        
        elif labels[neighbor_idx] is None:
            labels[neighbor_idx] = cluster_id
            new_neighbors = _region_query(points, neighbor_idx, eps)
            if len(new_neighbors) >= min_samples:
                neighbors = neighbors + new_neighbors
        
        i += 1
