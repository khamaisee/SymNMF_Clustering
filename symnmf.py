import sys
import numpy as np
import symnmfmodule


def parse_arguments(argv):
    """Parses command line arguments and validates basic types/goals"""
    if len(argv) != 4:
        print("An Error Has Occurred")
        sys.exit(1)
        
    k_str, goal, file_name = argv[1], argv[2], argv[3]
    
    if goal not in ["symnmf", "sym", "ddg", "norm"]:  
        print("An Error Has Occurred")
        sys.exit(1)
        
    try:
        k = int(k_str)
    except Exception:
        print("An Error Has Occurred")
        sys.exit(1)
        
    return k, goal, file_name


def read_data(file_name):
    """Reads data from the specified file and returns a list of points"""
    data = []
    try:
        with open(file_name, 'r') as f:
            for line in f:
                if not line.strip(): 
                    continue # Skip empty/trailing lines safely
                point = [float(x) for x in line.strip().split(',')]
                data.append(point)
    except Exception:
        print("An Error Has Occurred")
        sys.exit(1)
        
    if not data:
        print("An Error Has Occurred")
        sys.exit(1)
        
    return data


def init_H(W, k):
    """Initializes the H matrix uniformly based on the W matrix's mean."""
    try:
        m = np.mean(W)
        np.random.seed(1234)
        return np.random.uniform(0, 2 * np.sqrt(m / k), (len(W), k))
    except Exception:
        print("An Error Has Occurred")
        sys.exit(1)


def run_goal(goal, data, k):
    """Executes the specified C-extension goal and returns the result."""
    result = None
    if goal == "sym":
        try:
            result = symnmfmodule.sym(data)
        except Exception:
            print("An Error Has Occurred")
            sys.exit(1)
    elif goal == "ddg":
        try:
            result = symnmfmodule.ddg(data)
        except Exception:
            print("An Error Has Occurred")
            sys.exit(1)
    elif goal == "norm":
        try:
            result = symnmfmodule.norm(data)
        except Exception:
            print("An Error Has Occurred")
            sys.exit(1)
    elif goal == "symnmf":
        try:
            W = symnmfmodule.norm(data)
            W = np.array(W)
            H_init = init_H(W, k)
            result = symnmfmodule.symnmf(H_init.tolist(), W.tolist())
        except Exception:
            print("An Error Has Occurred")
            sys.exit(1) 
            
    return result


def main():
    """Main execution flow for SymNMF"""
    k, goal, file_name = parse_arguments(sys.argv)
    data = read_data(file_name)
    
    # Only validate k bounds if the goal actually requires k
    if goal == "symnmf":
        if k < 2 or k >= len(data):
            print("An Error Has Occurred")
            sys.exit(1)
            
    # Run logic
    result = run_goal(goal, data, k)
    
    # Print the matrix exactly to 4 decimal places
    if result:
        for row in result:
            print(",".join([f"{x:.4f}" for x in row]))


if __name__ == "__main__":
    main()