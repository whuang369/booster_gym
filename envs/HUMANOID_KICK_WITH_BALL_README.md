# HumanoidKickWithBall - Physical Ball Training

This implementation adds a **real physical ball actor** with full physics simulation for training humanoid kicking policies.

## Key Differences from Virtual Ball

### Virtual Ball (`HumanoidKick`)
- Ball is a virtual target position (no physics)
- Rewards based on foot position and velocity
- Faster, simpler, but no contact feedback
- `num_observations: 49`

### Real Ball (`HumanoidKickWithBall`)
- Ball is a physical sphere actor with collision/rolling/bouncing
- Rewards based on actual ball velocity after contact
- More realistic but slightly slower
- `num_observations: 52` (includes ball velocity)

## Files Created

1. **`envs/humanoid_kick_with_ball.py`** - Main task implementation
   - Creates robot + ball actors per environment
   - Tracks ball physics state
   - Rewards real ball velocity toward goal

2. **`envs/HumanoidKickWithBall.yaml`** - Configuration
   - Ball properties (mass, friction, restitution)
   - Observation dimensions updated (49→52)
   - Reward scales tuned for physical ball

3. **`envs/__init__.py`** - Updated to register new task

## Ball Properties (in YAML)

```yaml
ball:
  radius: 0.11        # Soccer ball ~22cm diameter
  mass: 0.43          # FIFA regulation ~430g
  friction: 0.6       # Ground friction coefficient
  restitution: 0.5    # Bounciness (0=no bounce, 1=perfect)
  color: [0.9, 0.3, 0.1]  # Orange RGB for visualization
  linear_damping: 0.1  # Air resistance
  angular_damping: 0.05  # Spin damping
```

## How to Train

### Basic training:
```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate booster-env
cd /home/apletters/Desktop/robotics/booster_gym

python train.py --task=HumanoidKickWithBall \
  --headless True \
  --sim_device cuda:0 \
  --rl_device cuda:0 \
  --num_envs 512 \
  --max_iterations 10000
```

### Test with fewer envs (if GPU memory limited):
```bash
python train.py --task=HumanoidKickWithBall \
  --headless True \
  --sim_device cuda:0 \
  --rl_device cuda:0 \
  --num_envs 64 \
  --max_iterations 100
```

### Play trained policy:
```bash
python play.py --task=HumanoidKickWithBall \
  --checkpoint=-1 \
  --headless False
```

## Observations (52 dims)

1. **Gravity projected** (3): Base orientation sensing
2. **Base angular velocity** (3): IMU gyro
3. **Ball position relative to base** (3): Ball location in robot frame
4. **Ball linear velocity** (3): **NEW** - How fast ball is moving
5. **Goal direction** (2): cos(yaw), sin(yaw)
6. **Gait phase** (2): cos(phase), sin(phase)
7. **Joint positions** (12): Deviation from default
8. **Joint velocities** (12): Joint speeds
9. **Previous actions** (12): Action history

## Privileged Observations (13 dims) - Critic only

1. **Base linear velocity** (3)
2. **Base height** (1)
3. **Ball position** (3)
4. **Ball velocity** (3)
5. **Ball angular velocity** (3)
6. **Goal direction** (2)

## Rewards

### Positive:
- **survival** (0.2): Alive bonus
- **ball_approach** (2.0): Foot → ball distance
- **kick_velocity** (10.0): **Ball velocity toward goal** (not foot!)
- **goal_align** (1.5): Base facing goal
- **feet_clearance** (0.3): Foot lift during swing

### Negative (penalties):
- **base_height** (-6.0): Height error
- **orientation** (-2.0): Trunk tilt
- **torques** (-1e-4): Energy use
- **action_rate** (-0.2): Action smoothness
- **dof_vel** (-5e-5): Joint speed penalty
- **collision** (-1.0): Unwanted body contacts

## Key Implementation Details

### Ball Actor Creation (`_create_envs`)
```python
# Create sphere asset
ball_opts = gymapi.AssetOptions()
ball_opts.density = mass / volume
ball_asset = self.gym.create_sphere(self.sim, radius, ball_opts)

# Spawn per environment
for i in range(num_envs):
    # ... create robot ...
    ball_handle = self.gym.create_actor(env, ball_asset, ball_pose, "ball", i, 0, 0)
    # Set material properties (friction, restitution)
```

### Ball State Tracking (`_init_buffers`)
```python
# Ball is a rigid body in body_states tensor
self.ball_pos = self.body_states[:, self.ball_body_index, 0:3]
self.ball_lin_vel = self.body_states[:, self.ball_body_index, 7:10]
self.ball_ang_vel = self.body_states[:, self.ball_body_index, 10:13]
```

### Ball Reset (`_reset_idx`)
```python
# Place ball at sampled target on episode reset
self.root_states_all[env_ids, 1, 0:3] = self.ball_targets[env_ids]
self.root_states_all[env_ids, 1, 2] += ball_radius  # Lift to surface
self.root_states_all[env_ids, 1, 7:13] = 0.0  # Zero velocity
```

### Reward Based on Real Physics (`_reward_kick_velocity`)
```python
# Reward actual ball velocity (not foot velocity!)
goal_dir = [cos(yaw), sin(yaw), 0]
ball_speed_forward = dot(self.ball_lin_vel, goal_dir)
return relu(ball_speed_forward)
```

## Tuning Tips

1. **Ball too heavy/light?** Adjust `ball.mass` (0.2-0.6 kg)
2. **Ball bounces too much?** Reduce `ball.restitution` (0.0-0.5)
3. **Ball doesn't roll?** Increase `ball.friction` (0.5-1.0)
4. **Reward dominated by kick?** Reduce `kick_velocity` scale
5. **Robot doesn't approach ball?** Increase `ball_approach` scale
6. **Training unstable?** Reduce `num_envs` or increase `learning_rate`

## Comparison Table

| Feature | HumanoidKick (Virtual) | HumanoidKickWithBall (Real) |
|---------|----------------------|---------------------------|
| Ball physics | None | Full (collision/roll/bounce) |
| Observations | 49 | 52 (+ball velocity) |
| Reward signal | Foot velocity | Ball velocity |
| Training speed | Faster | Slightly slower |
| Sim-to-real gap | Larger | Smaller |
| Contact feedback | No | Yes |
| Ball trajectory | N/A | Realistic |

## Expected Behavior

After training, the robot should:
1. **Approach** the ball while maintaining balance
2. **Align** body toward goal direction
3. **Swing** right foot through ball
4. **Impact** ball with sufficient force
5. Ball **rolls/flies** toward goal direction
6. **Recover** balance after kick

The policy learns from actual ball dynamics, making it more transferable to real hardware.

## MuJoCo Visualization

You can test your trained policy in MuJoCo with a real physical ball!

### Files for MuJoCo:
- **`resources/T1/T1_kick.xml`** - MuJoCo model with ball
- **`play_mujoco_kick.py`** - Visualization script

### How to use:

```bash
# After training in Isaac Gym
python play_mujoco_kick.py --task=HumanoidKickWithBall --checkpoint=-1
```

### Interactive controls:
- Type: `ball_x ball_y goal_yaw` (e.g., `0.8 0.1 0.2`)
- Type: `r` to reset ball to default position
- The robot will attempt to kick the ball toward the goal direction!

### What you'll see:
- Orange ball (sphere) with physics
- Robot approaching and kicking
- Ball rolling/bouncing based on contact
- Real-time policy execution at 50Hz

## Next Steps

1. Train for 5000-10000 iterations (~few hours on RTX 3090)
2. Monitor W&B: look for `kick_velocity` and `ball_approach` increasing
3. Test in Isaac Gym play mode first
4. Test in MuJoCo using `play_mujoco_kick.py` for cross-sim validation
5. If working well, export policy and test on real robot

## Troubleshooting

**Ball flies away immediately:**
- Reduce initial velocity randomization
- Check `ball.restitution` not too high

**Robot never contacts ball:**
- Increase `ball_approach` reward scale
- Make ball placement easier (closer range)
- Check ball radius/position in observation

**Training crashes:**
- Reduce `num_envs` (GPU memory)
- Check YAML syntax (especially ball section)
- Verify all reward functions exist

**Ball passes through robot:**
- Check collision groups
- Verify ball friction/contact properties
- Ensure `contact_collection: 1` in sim config

