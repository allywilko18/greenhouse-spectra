from scipy.constants import h, c, k, sigma, g, atomic_mass

# Sun / orbit (values from the project booklet, Ch. 15)
T_SUN = 5770.0              # K
R_SUN = 6.957e8             # m, IAU nominal solar radius
AU    = 1.495978707e11      # m, Earth-Sun distance D

# Earth / atmosphere
ALBEDO     = 0.296          # booklet: alpha = 0.296 +/- 0.002
ALBEDO_ERR = 0.002
P_SURFACE  = 101325.0       # Pa
M_AIR      = 28.97 * atomic_mass   # kg, mean mass of an air molecule
GAMMA_LR   = 0.00649        # K/m, lapse rate
ETA        = 0.75           # Ref. [4] parameter for T_trop
X_CO2      = 420e-6         # CO2 mixing ratio today
X_CO2_PRE  = 280e-6         # pre-industrial
