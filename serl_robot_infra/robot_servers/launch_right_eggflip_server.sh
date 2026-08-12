# Source the setup.bash file for the second ROS workspace
source "${ROS_WORKSPACE_SETUP:?Set ROS_WORKSPACE_SETUP to your ROS workspace setup.bash}"

# Change the ROS master URI to a different port
export ROS_MASTER_URI=http://localhost:11511

# Run the second instance of franka_server.py in the background
python franka_eggflip_server.py \
    --robot_ip="${FRANKA_ROBOT_IP:?Set FRANKA_ROBOT_IP}" \
    --gripper_type=None \
    --flask_url=127.0.0.2 \
    --ros_port=11511
