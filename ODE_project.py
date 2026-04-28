import os
import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import solve_continuous_are
import matplotlib.pyplot as plt

m1 = 50     # sprung mass
m2 = 250    # unsprung mass
Ks = 16000   # suspension stiffness
K1 = 190000  # tire stiffness
b = 1000     # damping

comp = True #1: compression(speed bump) 0: expansion (pothole)
# z = road displacement
def z(t): 
    if t>1 and comp == False:
        return 0.05
    elif t>1 and comp == True:
        return -0.05
    else: 
        return 0

A = np.array([[0,1,0,0],
              [-(Ks+K1)/m1,-b/m1,Ks/m1,b/m1 ],
              [0,0,0,1],
              [ Ks/m2,b/m2,-Ks/m2,-b/m2]])

B = np.array([[0],
              [-1/m1],
              [0],
              [1/m2]])   

Q = np.diag([0, 1000, 0, 100])
R = np.array([[0.0001]])

P  = solve_continuous_are(A, B, Q, R)
K  = np.linalg.inv(R) @ B.T @ P

def quarter_car_passive(t, X):
    x, x1, y, y1 = X  
    
    dxdt = x1
    
    dx1dt = (Ks/m1)*y + (b/m1)*y1 + (K1/m1)*z(t) - (b/m1)*x1 - ((Ks + K1)/m1)*x
    
    dydt = y1
    
    dy1dt = (Ks/m2)*x + (b/m2)*x1 - (Ks/m2)*y - (b/m2)*y1
    
    return [dxdt, dx1dt, dydt, dy1dt]


def quarter_car_active(t, X):
    x, x1, y, y1 = X  
    
    u = float(-K @ X)
    
    dxdt = x1
    
    dx1dt = (Ks/m1)*y + (b/m1)*y1 + (K1/m1)*z(t)- (b/m1)*x1 - ((Ks + K1)/m1)*x -u/m1
    
    dydt = y1
    
    dy1dt = (Ks/m2)*x + (b/m2)*x1 - (Ks/m2)*y - (b/m2)*y1 +u/m2
    
    return [dxdt, dx1dt, dydt, dy1dt]





'''Note that the state space form is differnent in both active and passive system
Passive system X' = AX +Ez Ez determines how z changes
active system X' = AX + Bu + Ez Bu determines how u(control force) changes'''




t_span = (0, 5)
t_eval = np.linspace(0, 5, 1000)

X0 = [0, 0, 0, 0]

solp = solve_ivp(quarter_car_passive, t_span, X0, t_eval=t_eval)
sola = solve_ivp(quarter_car_active, t_span, X0, t_eval=t_eval)


tp = solp.t
xp = solp.y[0]   # sprung mass
yp = solp.y[2]   # unsprung mass

ta = sola.t
xa = sola.y[0]   # sprung mass
ya = sola.y[2]   # unsprung mass

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(solp.t, solp.y[0], label='Unsprung Mass (x)', linewidth=2)
axes[0].plot(solp.t, solp.y[2], label='Sprung Mass (y)',   linewidth=2, linestyle='--')
axes[0].set_xlabel("Time (s)")
axes[0].set_ylabel("Displacement (m)")
axes[0].set_title("Passive Suspension")
axes[0].legend()
axes[0].grid()


axes[1].plot(sola.t, sola.y[0], label='Unsprung Mass (x)', linewidth=2)
axes[1].plot(sola.t, sola.y[2], label='Sprung Mass (y)',   linewidth=2, linestyle='--')
axes[1].set_xlabel("Time (s)")
axes[1].set_ylabel("Displacement (m)")
axes[1].set_title("Active Suspension (LQR)")
axes[1].legend()
axes[1].grid()

plt.suptitle("Quarter Car Suspension — Sprung vs Unsprung Mass Displacement", fontsize=13)
plt.tight_layout()
plt.show()