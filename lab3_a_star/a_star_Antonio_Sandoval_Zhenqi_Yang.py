import numpy as np
from matplotlib import pyplot as plt
from PIL import Image
import math
from collections import defaultdict
import sys


def h(cell, goal):
    """
        Function to compute the heuristic function given any position

        Args:
            cell: Tuple of the current cell
            goal: Tuple of the goal
        Output:
            h: euclidian distance from cell to goal
    """

    x, y = cell
    gx, gy = goal

    return math.hypot(x - gx, y - gy)

def get_neighbors(cell, grid_map, connectivity):
    """
        Function to return the list of the free neighbors given a cell

        Args:
            cell: Tuple of the given cell to get its neighbors
            grid_map: The grid map of the enviroment 
            connectivity: The type of connectivity (4 or 8)
        Output:
            neighbors: List of free neighbors and their corresponding cost
    """

    # Retrieving the sizes of the map (height, width)
    width, height = grid_map.shape

    # Unpack input
    x, y = cell    

    # Valid neighbors
    neighbors = []

    # List of tuples with the allowed movements
    moves_4 = [(1, 0), (0, 1), (-1, 0), (0, -1)]
    moves_8 = [(1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (-1, 1), (1, -1), (-1, -1)]

    moves = moves_4 if connectivity == 4 else moves_8

    for dx, dy in moves:
        nx = x + dx
        ny = y + dy

        # Check boundaries and if the grid map is empty
        # with grid_map[ny, nx] Retrieves 140 as the cost
        if (nx >= 0 and nx < width and ny >= 0 and ny < height) and grid_map[nx, ny] == 0:
            # Append nx and ny to list and its cost
            neighbors.append(((nx, ny), math.hypot(dx, dy)))


    return neighbors

def reconstruct_path(came_from, current):
    """
        Function to return the path from the current 

        Args:
            came_from: pi dictionary with the parent of the current cell
            current: cell in with which we start constructing the path
        Output:
            total_path: List of tuples of the path from the first parent (start) to the current cell
    
    """

    # Initialize path with the current in it
    total_path = [current]

    # Follow parents back to the start
    while current in came_from:
        current = came_from[current]
        # Add the current to total_path
        total_path.append(current)

    total_path.reverse()

    return total_path

def A_star(grid_map, start, goal, h, connectivity):
    """
    Function to compute de A_star algorithm
    
    Args:
        grid_map:
        start: Start configuration
        goal: Goal configuration
        h: heuristic function
        connectivity: The type of connectivity (4 or 8)
    Output:
        The path to goal as list of tuples and the cost
    """

    # Initialize cells waiting to be expanded (O)  
    open_set = [start]

    # Intialize pi, parent of the cell. Key is the cell and value is the parent
    came_from = {}

    # https://www.ascendientlearning.com/blog/using-defaultdic
    g_score = defaultdict(lambda: float('inf'))
    g_score[start] = 0

    f_score = defaultdict(lambda: float('inf'))
    f_score[start] = g_score[start] + h(start, goal)

    while open_set:
        # Return cell in open_set with lowest f_score
        current = min(open_set, key=lambda c: f_score[c])

        # Goal found
        if current == goal:
            # Return path to goal
            return reconstruct_path(came_from, current), g_score[current]
         
        # Remove the current cell from O
        open_set.remove(current)

        for neighbor, cost in get_neighbors(current, grid_map, connectivity):
            # g_score + cost
            tentative_g = g_score[current] + cost

            if tentative_g < g_score[neighbor]:
                came_from[neighbor] = current
                # Cost from start to neighbor
                g_score[neighbor] = tentative_g
                # Estimated total cost
                f_score[neighbor] = g_score[neighbor] + h(neighbor, goal)
                
                # Make sure neighbor is to be expanded
                if neighbor not in open_set:
                    open_set.append(neighbor)

    # If no path        
    return None, None


image = Image.open(sys.argv[1]).convert('L')

# Rearrange the img into a 2D matrix and normalizes it, image is width x height so grid_map must be 
grid_map = np.array(image) / 255
# Binarize it
grid_map[grid_map > 0.5] = 1
grid_map[grid_map <= 0.5] = 0
# Invert colors to make 0 free and 1 occupied
grid_map = (grid_map * -1) + 1

q_start = (int(sys.argv[2]), int(sys.argv[3]))
q_goal = (int(sys.argv[4]), int(sys.argv[5]))

for connectivity in (4, 8):
    path, cost = A_star(grid_map, q_start, q_goal, h, connectivity)

    if path is None:
        print("No path found")
        continue 


    print("connectivity: ", connectivity)
    print("Path cost: ", cost)
    print("Path: ", path)

    # Plot
    xp = [cell[0] for cell in path]
    yp = [cell[1] for cell in path]

    plt.matshow(grid_map)
    plt.plot(yp, xp, 'r')
    plt.show()
    

