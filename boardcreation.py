import random
import numpy as np
from dataclasses import dataclass
from enum import Enum
from typing import List, Tuple, Dict, Optional, Any, Set
from itertools import combinations


# ========================
# Basic Types & Constants
# ========================

class Resource(Enum):
    WOOD = "wood"
    BRICK = "brick"
    SHEEP = "sheep"
    WHEAT = "wheat"
    ORE = "ore"
    DESERT = "desert"

# Number tokens (chits) for standard base-game Catan (excluding 7)
NUMBER_TOKENS: List[int] = [
    2,
    3, 3,
    4, 4
    5, 5,
    6, 6,
    8, 8,
    9, 9,
    10, 10,
    11, 11,
    12
]  # total 18


# Resource distribution for standard base-game Catan
RESOURCE_POOL: List[Resource] = (
    [Resource.WOOD] * 4 +
    [Resource.BRICK] * 3 +
    [Resource.SHEEP] * 4 +
    [Resource.WHEAT] * 4 +
    [Resource.ORE] * 3 +
    [Resource.DESERT] * 1
)  # total 19


# Neighbor directions in cube coordinates for hex grids
CUBE_DIRECTIONS = [
    (1, -1, 0),
    (1, 0, -1),
    (0, 1, -1),
    (-1, 1, 0),
    (-1, 0, 1),
    (0, -1, 1),
]


@dataclass
class HexTile:
    """A single hex tile on the Catan board."""
    index: int                     # 0..18
    cube_coord: Tuple[int, int, int]  # (x, y, z) with x + y + z = 0
    resource: Resource
    number: Optional[int]          # None for desert


# ======================
# Value Calculations
# ======================

# 2d6 dice probabilities
DICE_PROB = {
    2: 1/36,
    3: 2/36,
    4: 3/36,
    5: 4/36,
    6: 5/36,
    8: 5/36,
    9: 4/36,
    10: 3/36,
    11: 2/36,
    12: 1/36,
}

# Fixed order of resources for vectors
RESOURCE_ORDER = [
    Resource.WOOD,
    Resource.BRICK,
    Resource.SHEEP,
    Resource.WHEAT,
    Resource.ORE,
]

RESOURCE_INDEX = {res: i for i, res in enumerate(RESOURCE_ORDER)}

import numpy as np

# 2d6 dice probabilities
DICE_PROB = {
    2: 1/36,
    3: 2/36,
    4: 3/36,
    5: 4/36,
    6: 5/36,
    8: 5/36,
    9: 4/36,
    10: 3/36,
    11: 2/36,
    12: 1/36,
}

# Fixed order of resources for vectors
RESOURCE_ORDER = [
    Resource.WOOD,
    Resource.BRICK,
    Resource.SHEEP,
    Resource.WHEAT,
    Resource.ORE,
]

RESOURCE_INDEX = {res: i for i, res in enumerate(RESOURCE_ORDER)}

def features_for_pair(
    board: Board,
    inter_a: Intersection,
    inter_b: Intersection
) -> Dict[str, Any]:
    """
    Compute heuristic features for a pair of starting settlements (inter_a, inter_b).
    """
    # Production vectors for each intersection
    v_a = expected_production_for_intersection(board, inter_a)
    v_b = expected_production_for_intersection(board, inter_b)
    prod_vec = v_a + v_b

    # Total expected production per roll
    total_prod = float(prod_vec.sum())

    # Resource balance: high when production is spread, low when skewed
    if total_prod > 0:
        # normalize to percentages then compute variance
        normalized = prod_vec / total_prod
        balance = 1.0 / (1.0 + float(np.var(normalized)))
    else:
        balance = 0.0

    # Coverage: how many distinct resources you can produce at all
    coverage = int(np.count_nonzero(prod_vec > 0.0))

    # Number diversity: probability that a roll gives you at least one card
    #
    # We approximate by union of dice numbers you touch (ignoring correlations
    # from multiple tiles with same number, which is fine for scoring).
    touched_numbers: Set[int] = set()
    for inter in (inter_a, inter_b):
        for hex_idx in inter.adjacent_hexes:
            tile = board.tiles[hex_idx]
            num = tile.number
            if num in DICE_PROB:
                touched_numbers.add(num)
    number_diversity = sum(DICE_PROB[n] for n in touched_numbers)

    # Six/eight load: how much "mass" you have on 6s and 8s (robber bait proxy)
    six_eight_load = 0.0
    for inter in (inter_a, inter_b):
        for hex_idx in inter.adjacent_hexes:
            tile = board.tiles[hex_idx]
            if tile.number in (6, 8) and tile.resource != Resource.DESERT:
                six_eight_load += DICE_PROB[tile.number]

    return {
        "prod_vec": prod_vec,                  # np.array shape (5,)
        "total_prod": total_prod,              # float
        "balance": balance,                    # float
        "coverage": coverage,                  # int 0..5
        "number_diversity": number_diversity,  # float
        "six_eight_load": six_eight_load,      # float
    }

def score_pair_features(feat: Dict[str, Any]) -> float:
    """
    Combine the features into a single heuristic score.

    You can tune the weights based on playtesting.
    """
    # Hand-tuned weights (feel free to adjust)
    alpha_prod = 1.0     # importance of total production
    beta_balance = 1.0   # importance of balanced resources
    gamma_div = 1.5      # importance of number diversity
    delta_robber = 0.8   # penalty for being heavy on 6/8
    epsilon_coverage = 1.2  # reward for covering many resource types

    return (
        alpha_prod * feat["total_prod"] +
        beta_balance * feat["balance"] +
        gamma_div * feat["number_diversity"] +
        epsilon_coverage * feat["coverage"] -
        delta_robber * feat["six_eight_load"]
    )


def best_starting_pair_on_board(
    board: Board
) -> Tuple[Intersection, Intersection, float, Dict[str, Any]]:
    """
    Among all legal starting pairs for a single player on this board,
    return the pair with the highest heuristic score.

    Returns:
        (best_inter_a, best_inter_b, best_score, best_feat_dict)
    """
    pairs = all_legal_starting_pairs(board)
    if not pairs:
        raise RuntimeError("No legal starting pairs found (this should not happen).")

    best_pair = None
    best_score = float("-inf")
    best_feat = None

    for inter_a, inter_b in pairs:
        feat = features_for_pair(board, inter_a, inter_b)
        score = score_pair_features(feat)
        if score > best_score:
            best_score = score
            best_pair = (inter_a, inter_b)
            best_feat = feat

    return best_pair[0], best_pair[1], best_score, best_feat

# ======================
# Coordinate Generation
# ======================

def generate_cube_coords_radius(radius: int = 2) -> List[Tuple[int, int, int]]:
    """
    Generate cube coordinates for all hexes in a hexagon of given radius.
    For radius=2, this yields 19 coordinates in a 3-4-5-4-3 layout (standard Catan).
    """
    coords = []
    for x in range(-radius, radius + 1):
        for y in range(-radius, radius + 1):
            z = -x - y
            if -radius <= z <= radius:
                coords.append((x, y, z))
    return coords  # length should be 19 for radius=2


def build_coord_index_maps(
    coords: List[Tuple[int, int, int]]
) -> Tuple[Dict[Tuple[int, int, int], int], Dict[int, Tuple[int, int, int]]]:
    """
    Build mapping from cube coordinate -> tile index and back.
    The ordering of coords determines tile indices.
    """
    coord_to_index: Dict[Tuple[int, int, int], int] = {}
    index_to_coord: Dict[int, Tuple[int, int, int]] = {}
    for idx, c in enumerate(coords):
        coord_to_index[c] = idx
        index_to_coord[idx] = c
    return coord_to_index, index_to_coord


def compute_adjacency(
    coords: List[Tuple[int, int, int]]
) -> List[List[int]]:
    """
    For each tile index, compute the list of neighboring tile indices.
    Two tiles are neighbors if their cube coordinates differ by one of the
    six hex directions.
    """
    coord_to_index, _ = build_coord_index_maps(coords)
    adjacency: List[List[int]] = [[] for _ in coords]

    for idx, (x, y, z) in enumerate(coords):
        for dx, dy, dz in CUBE_DIRECTIONS:
            neighbor_coord = (x + dx, y + dy, z + dz)
            if neighbor_coord in coord_to_index:
                neighbor_idx = coord_to_index[neighbor_coord]
                adjacency[idx].append(neighbor_idx)

    return adjacency


# ===========================
# Board Generation Functions
# ===========================

def assign_resources() -> List[Resource]:
    """
    Randomly assign resources to 19 tiles according to the standard pool.
    Returns a list of length 19 with Resource entries.
    """
    pool = RESOURCE_POOL.copy()
    random.shuffle(pool)
    return pool


def assign_numbers(resources: List[Resource],
                   coords: List[Tuple[int, int, int]],
                   adjacency: List[List[int]],
                   max_attempts: int = 10000) -> List[Optional[int]]:
    """
    Assign number tokens to the tiles, respecting:
    - Desert tile(s) get no number (None)
    - All NUMBER_TOKENS are used
    - No 6 and 8 are adjacent to each other

    Returns a list of length 19 where each entry is either an int or None.
    Raises RuntimeError if a valid assignment is not found within max_attempts.
    """
    if len(resources) != len(coords):
        raise ValueError("Resources list length must match number of coordinates.")

    num_tiles = len(resources)
    desert_indices = [i for i, r in enumerate(resources) if r == Resource.DESERT]

    if len(desert_indices) != 1:
        # Standard base game has exactly one desert; you can relax this if you want expansions.
        raise ValueError(f"Expected exactly 1 desert, found {len(desert_indices)}.")

    desert_index = desert_indices[0]

    # Indices that will receive number tokens (all except desert)
    numbered_indices = [i for i in range(num_tiles) if i != desert_index]

    tokens = NUMBER_TOKENS.copy()
    if len(tokens) != len(numbered_indices):
        raise ValueError("Number of tokens must match number of non-desert tiles.")

    for attempt in range(max_attempts):
        random.shuffle(tokens)
        numbers: List[Optional[int]] = [None] * num_tiles

        for idx, tile_idx in enumerate(numbered_indices):
            numbers[tile_idx] = tokens[idx]
        numbers[desert_index] = None

        if not has_adjacent_six_eight(numbers, adjacency):
            return numbers

    raise RuntimeError("Failed to assign numbers without adjacent 6/8 within max_attempts.")


def has_adjacent_six_eight(
    numbers: List[Optional[int]],
    adjacency: List[List[int]]
) -> bool:
    """
    Return True if there exists at least one pair of adjacent tiles that both
    have a 6 or 8 token.
    """
    n = len(numbers)
    for i in range(n):
        if numbers[i] not in (6, 8):
            continue
        for j in adjacency[i]:
            if numbers[j] in (6, 8):
                return True
    return False


def generate_random_catan_board(
    max_attempts: int = 1000
) -> Tuple[List[HexTile], List[List[int]]]:
    """
    Generate a full Catan board:
    - 19 hex tiles in a radius-2 hex layout
    - Standard resource distribution
    - Standard number token distribution
    - No 6 and 8 adjacent

    Returns:
        tiles: List[HexTile] of length 19
        adjacency: adjacency list for the 19 tiles
    """
    coords = generate_cube_coords_radius(radius=2)
    if len(coords) != 19:
        raise RuntimeError("Expected 19 coords for radius 2.")

    adjacency = compute_adjacency(coords)

    for attempt in range(max_attempts):
        resources = assign_resources()
        try:
            numbers = assign_numbers(resources, coords, adjacency)
        except RuntimeError:
            # Could not find a valid number assignment for this resource layout;
            # try again with a different resource shuffle.
            continue

        tiles: List[HexTile] = []
        for idx, coord in enumerate(coords):
            tile = HexTile(
                index=idx,
                cube_coord=coord,
                resource=resources[idx],
                number=numbers[idx]
            )
            tiles.append(tile)

        return tiles, adjacency

    raise RuntimeError("Failed to generate a valid board within max_attempts.")

@dataclass
class Intersection:
    """
    A settlement/ city spot (corner of hexes).
    - id: global index (0..53 for a standard board)
    - vertex_coord: an abstract coordinate in a derived cube-vertex space
    - adjacent_hexes: indices of hex tiles that touch this intersection (1–3 of them)
    - neighbors: intersection ids directly connected by an edge (one road away)
    """
    id: int
    vertex_coord: Tuple[int, int, int]
    adjacent_hexes: List[int]
    neighbors: List[int]

def build_intersections_from_tiles(
    tiles: List[HexTile]
) -> Tuple[List[Intersection], List[List[int]]]:
    """
    Given the list of HexTile (with cube_coord), construct all settlement spots (intersections).

    Returns:
        intersections: list of Intersection objects (should be 54 on a standard radius-2 board)
        hex_to_intersections: list of length len(tiles);
                              hex_to_intersections[i] is a list of the 6 intersection ids
                              (corners) around tile i, in consistent clockwise order.
    """

    # Step 1: extract cube coords of hex centers
    coords: List[Tuple[int, int, int]] = [tile.cube_coord for tile in tiles]

    # Step 2: assign a vertex coordinate to each of the 6 corners of each hex
    #
    # For a hex center at cube coord C and two neighboring directions d_i, d_j,
    # the corner shared by those three hexes (C, C + d_i, C + d_j) has
    # (scaled) cube vertex coord: V = 3*C + d_i + d_j
    #
    # We use direction pairs (0,1), (1,2), (2,3), (3,4), (4,5), (5,0)
    # to get the 6 corners in a consistent order around each hex.
    vertex_to_index: Dict[Tuple[int, int, int], int] = {}
    intersections_temp: List[Dict] = []  # temporary structure before creating dataclasses
    hex_to_verts: List[List[int]] = []

    for hex_idx, (x, y, z) in enumerate(coords):
        vert_indices_for_hex: List[int] = []
        for k in range(6):
            dx1, dy1, dz1 = CUBE_DIRECTIONS[k]
            dx2, dy2, dz2 = CUBE_DIRECTIONS[(k + 1) % 6]
            vx = 3 * x + dx1 + dx2
            vy = 3 * y + dy1 + dy2
            vz = 3 * z + dz1 + dz2
            vertex_coord = (vx, vy, vz)

            if vertex_coord not in vertex_to_index:
                v_id = len(vertex_to_index)
                vertex_to_index[vertex_coord] = v_id
                intersections_temp.append({
                    "vertex_coord": vertex_coord,
                    "adjacent_hexes": [hex_idx],
                    "neighbors": set(),  # will fill later
                })
            else:
                v_id = vertex_to_index[vertex_coord]
                intersections_temp[v_id]["adjacent_hexes"].append(hex_idx)

            vert_indices_for_hex.append(v_id)

        # This list of 6 ids is in a consistent ring order (clockwise or counter-clockwise)
        hex_to_verts.append(vert_indices_for_hex)

    # At this point:
    # - vertex_to_index maps vertex cube coords -> intersection id
    # - intersections_temp[i]["adjacent_hexes"] lists hex indices touching that intersection
    # - hex_to_verts[i] has the 6 intersection ids around hex i in order

    num_intersections = len(intersections_temp)

    # Step 3: build adjacency between intersections (corners connected by edges/roads)
    #
    # For each hex, connect its 6 corners in a cycle: (v0-v1, v1-v2, ..., v5-v0).
    intersection_neighbors: List[set] = [set() for _ in range(num_intersections)]

    for vert_indices_for_hex in hex_to_verts:
        for i in range(6):
            a = vert_indices_for_hex[i]
            b = vert_indices_for_hex[(i + 1) % 6]
            intersection_neighbors[a].add(b)
            intersection_neighbors[b].add(a)

    # Step 4: finalize Intersection dataclasses
    intersections: List[Intersection] = []
    for i, temp in enumerate(intersections_temp):
        intersections.append(
            Intersection(
                id=i,
                vertex_coord=temp["vertex_coord"],
                adjacent_hexes=temp["adjacent_hexes"],
                neighbors=sorted(list(intersection_neighbors[i])),
            )
        )

    return intersections, hex_to_verts

def are_intersections_adjacent(
    i1: Intersection,
    i2: Intersection
) -> bool:
    """
    True if there is a road-length edge between these two intersections.
    (Used for the distance rule: you cannot place settlements on adjacent intersections.)
    """
    return i2.id in i1.neighbors


# ================
# Legality Checks
# ================

@dataclass
class Board:
    tiles: List[HexTile]                 # 19 tiles
    tile_adjacency: List[List[int]]      # neighbors per tile index
    intersections: List[Intersection]    # ~54 intersections
    hex_to_intersections: List[List[int]]  # for tile i -> 6 intersection ids

def generate_full_board() -> Board:
    """
    Convenience function:
    - Generates a rule-abiding random Catan board (resources + numbers + no 6/8 adjacency)
    - Builds intersections and their adjacency

    Returns:
        Board object with tiles, tile_adjacency, intersections, hex_to_intersections
    """
    tiles, tile_adjacency = generate_random_catan_board()
    intersections, hex_to_intersections = build_intersections_from_tiles(tiles)
    return Board(
        tiles=tiles,
        tile_adjacency=tile_adjacency,
        intersections=intersections,
        hex_to_intersections=hex_to_intersections,
    )

def are_intersections_too_close(
    a: Intersection,
    b: Intersection
) -> bool:
    """
    True if Catan's distance rule is violated between these two intersections:
    - same intersection
    - directly neighboring via an edge
    """
    if a.id == b.id:
        return True
    return b.id in a.neighbors  # neighbors is symmetric


def build_intersection_distance_matrix(
    intersections: List[Intersection]
) -> List[List[bool]]:
    """
    Returns a matrix M where:
        M[i][j] = True  if intersections i and j are 'too close' for both to host settlements
        M[i][j] = False otherwise
    """
    n = len(intersections)
    M = [[False] * n for _ in range(n)]
    for inter in intersections:
        i = inter.id
        M[i][i] = True  # same node
        for nb in inter.neighbors:
            M[i][nb] = True
            M[nb][i] = True
    return M

def all_starting_spots(board: Board) -> List[Intersection]:
    """
    On an empty board, every intersection is a potential starting spot.
    (We don't restrict coast vs inland here.)
    """
    return board.intersections

def all_legal_starting_pairs(board: Board) -> List[Tuple[Intersection, Intersection]]:
    """
    Enumerate all ordered pairs of intersections (i < j) where a single player
    could legally place BOTH of their starting settlements on an initially empty board,
    respecting the distance rule (no adjacent settlements).
    """
    intersections = board.intersections
    n = len(intersections)
    too_close = build_intersection_distance_matrix(intersections)

    legal_pairs: List[Tuple[Intersection, Intersection]] = []

    # We treat pairs as unordered (i < j), since "first" vs "second" settlement
    # doesn't matter for legality. For turn-order logic, we handle that later.
    for i, j in combinations(range(n), 2):
        if not too_close[i][j]:
            legal_pairs.append((intersections[i], intersections[j]))

    return legal_pairs

# ================
# Pretty Printing
# ================

def print_board(tiles: List[HexTile], adjacency: List[List[int]]) -> None:
    """
    Simple text representation: prints each tile with its index, coord,
    resource, number, and neighbors.
    """
    print("Catan Board:")
    for tile in tiles:
        neighbors = adjacency[tile.index]
        res = tile.resource.value
        num = tile.number if tile.number is not None else "-"
        print(
            f"Tile {tile.index:2d} | coord={tile.cube_coord} | "
            f"resource={res:6s} | number={num:>2} | neighbors={neighbors}"
        )

# ============
# Example run
# ============

if __name__ == "__main__":
    board = generate_full_board()

    print(f"Tiles: {len(board.tiles)}")
    print(f"Intersections: {len(board.intersections)}")

    pairs = all_legal_starting_pairs(board)
    print(f"Legal starting pairs: {len(pairs)}")

    a, b, score, feat = best_starting_pair_on_board(board)
    print("\nBest starting pair (by heuristic):")
    print(f"  Intersections: {a.id} and {b.id}")
    print(f"  Score: {score:.4f}")
    print(f"  Production vector [wood, brick, sheep, wheat, ore]: {feat['prod_vec']}")
    print(f"  Total prod: {feat['total_prod']:.4f}")
    print(f"  Balance: {feat['balance']:.4f}")
    print(f"  Coverage: {feat['coverage']}")
    print(f"  Number diversity: {feat['number_diversity']:.4f}")
    print(f"  Six/Eight load: {feat['six_eight_load']:.4f}")
