import numpy as np

# f: function to find the root of
# a, b: interval endpoints
# r: relative tolerance for bisection
# maxit: maximum number of iterations
# tol: tolerance for stopping criterion
# inexact: which of the inexact Newton-Raphson methods to use

def bisection_newton(f, a, b, r=0.5, maxit=100, tol=10e-12, inexact='centralMethod'):
    x = a  # Start with the midpoint of the interval
    k = 0  # Iteration counter
    fx = f(x)
    err = abs(fx)

    # Arrays to store history
    xValues = [x]
    methods = ['init']
    intervals = [(a, b)]
    
    initIntervalSize = abs(b - a)  # Initial interval size to check for stopping
    h = np.finfo(float).eps ** 0.5  # Small step for finite differences

    while err > tol and k < maxit:  # While solution is not close enough and max iterations not reached
        if inexact == 'forwardMethod' or (x - h <= a):
            dfx = (f(x + h) - f(x)) / h  # Forward difference
        elif inexact == 'backwardMethod' or (x + h >= b):
            dfx = (f(x) - f(x - h)) / h  # Backward difference
        else:
            dfx = (f(x + h) - f(x - h)) / (2 * h)  # Centered difference
            
        intervals.append((a, b)) # Current interval is used in the current calculations. Updated later on for the next iteration

        methodSwitch = True
        if abs(dfx) <= h or (a < x > b): # If derivative is close to 0 or x is outside the interval, use Bisection
            methodSwitch = False
        
        if methodSwitch and abs(b - a) <= r * initIntervalSize: # If interval size is small enough, use Newton-Raphson
            method = 'newton'
            xNew = x - fx / dfx
        else: 
            method = 'bisect'
            xNew = (a + b) / 2  # Midpoint
            if f(a) * f(xNew) < 0: # Check if endpoints have different signs
                b = xNew # Update left endpoint as midpoint
            else:
                a = xNew # Update right endpoint as midpoint
            
        x = xNew
        xValues.append(x)
        fx = f(x)
        err = abs(fx)
        k += 1
        methods.append(method)

    return x, err, k, xValues, methods, intervals

# Function for root-finding
f = lambda x: np.tanh(x - np.pi)

# [-3, 4]:
a = -3
b = 4
x, err, k, xValues, methods, intervals = bisection_newton(f, a, b)

# Print output in the desired format
print("Interval: [-3, 4]")
print("Approximate Root: ", x)
print("Error: ", err)
print("Number of Iterations: ", k)
print("--------------------------------------------------------------")
print(f"{'k':<4} {'x_k':<15} {'|f(x_k)|':<16} {'Method':<10} {'Interval'}")
print("--------------------------------------------------------------")

for i in range(k):
    fx = f(xValues[i])
    method = methods[i]
    interval = intervals[i]

    print(f"{i:<4} {xValues[i]:<15.11g} {abs(fx):<16.7e} {method:<10} [{interval[0]:<6.3f}, {interval[1]:.1f}]")
    

print("--------------------------------------------------------------")

# [-3, 4]:
a = -322
b = 14
x, err, k, xValues, methods, intervals = bisection_newton(f, a, b)

# Print output in the desired format
print("Interval: [-322, 14]")
print("Approximate Root: ", x)
print("Error: ", err)
print("Number of Iterations: ", k)
print("--------------------------------------------------------------")
print(f"{'k':<4} {'x_k':<15} {'|f(x_k)|':<16} {'Method':<10} {'Interval'}")
print("--------------------------------------------------------------")

for i in range(k):
    fx = f(xValues[i])
    method = methods[i]
    interval = intervals[i]

    print(f"{i:<4} {xValues[i]:<15.11g} {abs(fx):<16.7e} {method:<10} [{interval[0]:<6.3f}, {interval[1]:.1f}]")
print("--------------------------------------------------------------")


