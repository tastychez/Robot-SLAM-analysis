# Pose Graph Pseudocode

## Data Structures

Node:
    id
    pose = (x, y, theta)
    lidar_scan

Edge:
    from_id
    to_id
    measurement = (dx, dy, dtheta)
    information_matrix
    edge_type = odometry or loop_closure


## Pose Graph

CLASS PoseGraph:

    FUNCTION initialize(initial_scan):

        nodes = empty list
        edges = empty list

        add_node((0, 0, 0), initial_scan)


    FUNCTION add_node(pose, lidar_scan):

        id = length of nodes

        Create node:
            id = id
            pose = pose
            lidar_scan = lidar_scan

        Append node to nodes

        RETURN id


    FUNCTION add_edge(i, j, measurement, information, type):

        IF node i or node j does not exist:
            RETURN error

        Create edge:
            from_id = i
            to_id = j
            measurement = measurement
            information_matrix = information
            edge_type = type

        Append edge to edges


    FUNCTION calculate_new_pose(previous_pose, measurement):

        x, y, theta = previous_pose
        dx, dy, dtheta = measurement

        new_x = x + dx*cos(theta) - dy*sin(theta)
        new_y = y + dx*sin(theta) + dy*cos(theta)
        new_theta = theta + dtheta

        RETURN (new_x, new_y, new_theta)


    FUNCTION add_odometry(measurement, information, lidar_scan):

        previous_node = last node in nodes

        new_pose = calculate_new_pose(
            previous_node.pose, measurement
        )

        new_id = add_node(new_pose, lidar_scan)

        add_edge(
            previous_node.id,
            new_id,
            measurement,
            information,
            "odometry"
        )


    FUNCTION add_loop_closure(i, j, measurement, information):

        IF i == j:
            RETURN error

        add_edge(
            i,
            j,
            measurement,
            information,
            "loop_closure"
        )