import random
import numpy as numpy
try:
    import pygame
except ImportError:
    pygame = None
from math import sin, cos


class Lorenz:
    def __init__(self):

        # initial states for the strange attractor
        self.MinXvalue, self.MaxXvalue = -30, 30
        self.minYvalue, self.MaxYvalue = -30, 30
        self.minZvalue, self.MaxZvalue = -40, 0
        # initial starting points
        self.X = 0.1
        self.Y = 0
        self.Z = 0
        # inital states for one lorenz attarctor at a time, this will be used for the drawing
        self.startingX, self.startingY, self.startingZ = self.X, self.Y, self.Z
        # inital states for the loops, so each lorenz attarctor will be passed through this for processing in the solve_system method
        self.initialXvalue, self.initialYvalue, self.initialZvalue = self.X, self.Y, self.Z
        self.states = None
        self.count = 0
        self.number_of_frames = 0
        self.PixelColour = (10, 100, 65)
        self.dt = 0.01
        self.tm = 11
        self.nt = int(self.tm/self.dt)
        self.t = numpy.linspace(0, self.tm, self.nt + 1)
        # Initiate states for the approximation
        self.sigma, self.beta, self.rho = 10, 8/3, 28
    # lorenz system

    def xt(self, x, y, z, t):
        return (self.sigma * (y - x))

    def yt(self, x, y, z, t):
        return (x * (self.rho - z) - y)

    def zt(self, x, y, z, t):
        return (x * y - self.beta * z)

    def integrate(self, xt, yt, zt, n, T, predictor_corrector=False):
        """Advance the complete vector state at each timestep."""
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise ValueError("n must be a positive integer")
        if not numpy.isfinite(T) or T <= 0:
            raise ValueError("T must be positive and finite")
        h = T / n
        time = numpy.linspace(0.0, T, n + 1)
        state = numpy.empty((n + 1, 3))
        state[0] = self.initialXvalue, self.initialYvalue, self.initialZvalue
        if not numpy.isfinite(state[0]).all():
            raise ValueError("Initial state must be finite")

        def f(u, t):
            return numpy.asarray([xt(*u, t), yt(*u, t), zt(*u, t)])

        derivatives = [f(state[0], 0.0)]
        for k in range(n):
            u, t = state[k], time[k]
            a = derivatives[-1]
            if predictor_corrector and k >= 3:
                # AB4 predictor, AM4 corrector, evaluated at the predicted vector.
                b, c, d = derivatives[-2], derivatives[-3], derivatives[-4]
                pred = u + h * (55*a - 59*b + 37*c - 9*d) / 24
                state[k+1] = u + h * (9*f(pred, t+h) + 19*a - 5*b + c) / 24
            else:
                b = f(u + h*a/2, t+h/2)
                c = f(u + h*b/2, t+h/2)
                d = f(u + h*c, t+h)
                state[k+1] = u + h*(a + 2*b + 2*c + d)/6
            if not numpy.isfinite(state[k+1]).all():
                raise FloatingPointError(f"Non-finite state at step {k+1}")
            derivatives.append(f(state[k+1], time[k+1]))
            derivatives = derivatives[-4:]
        return (*state.T, time)

    def Runge_Kutta_Approximation(self, xt, yt, zt, n=10000, T=10):
        return self.integrate(xt, yt, zt, n, T)

    def PredictorCorrector(self, xt, yt, zt, n=10000, T=10):
        return self.integrate(xt, yt, zt, n, T, predictor_corrector=True)

    def solve_system(self):
        self.states = self.Runge_Kutta_Approximation(self.xt, self.yt, self.zt, n=100000, T=100)
        self.X, self.Y, self.Z = (axis[0] for axis in self.states[:3])
        self.startingX, self.startingY = self.X, self.Y
        self.count = 1
        
    def step_function(self):
        self.startingX, self.startingY = self.X, self.Y
        Xval = self.states[0]
        Yval = self.states[1]
        Zval = self.states[2]
        if self.count < Xval.size:
            self.X = Xval[self.count]
            self.Y = Yval[self.count]
            self.Z = Zval[self.count]
            self.count += 1
    # this function creates a smoother curve ------------------------------------------------

    def DrawToScreen(self, X, Y, MinXvalue, MaxXvalue, MinYvalue, MaxYvalue, width, height):
        return (width * (X-MinXvalue)/(MaxXvalue-MinXvalue),
                height * (MaxYvalue-Y)/(MaxYvalue-MinYvalue))

    def get_new_x_position(self, width):
        newXposition = width * \
            (
                (
                    self.X - self.MinXvalue) /
                (
                    self.MaxXvalue - self.MinXvalue
                )
            )
        return newXposition

    def get_new_y_position(self, height):
        newYposition = height * \
            (
                (
                    self.Y - self.minYvalue) /
                (
                    self.MaxYvalue - self.minYvalue
                )
            )
        return newYposition

    def DrawingFunction(self, ParametricSurface):
        
        ParametricSurface = pygame.display.get_surface()
        width, height = self.get_dimensions(ParametricSurface)
        oldPosition = self.DrawToScreen(
            self.startingX,
            self.startingY,
            self.MinXvalue,
            self.MaxXvalue,
            self.minYvalue,
            self.MaxYvalue,
            width,
            height)
        newPosition = self.DrawToScreen(
            self.X,
            self.Y,
            self.MinXvalue,
            self.MaxXvalue,
            self.minYvalue,
            self.MaxYvalue,
            width, height)
        LineSegment = pygame.draw.aaline(
            ParametricSurface,
            self.PixelColour,
            oldPosition,
            newPosition,
            1)
        return LineSegment
    
    def get_dimensions(self, ParametricSurface):
        width, height = ParametricSurface.get_width(), ParametricSurface.get_height()
        return width, height
    
class LorenzApplication:
    def __init__(self):
        self.isRunning = True
        self.ParametricSurface = None
        self.fpsClock = None
        self.attractors = []
        self.size = self.width, self.height = 2048, 1080
        self.count = 0
        self.outputCount = 1

    def on_init(self):
        if pygame is None:
            raise RuntimeError("Install pygame for the interactive visualisation.")
        pygame.init()
        pygame.display.set_caption('Lorenz Attractor')
        self.displaySurface = pygame.display.set_mode((self.size))
        self.isRunning = True
        self.fpsClock = pygame.time.Clock()
        self.get_colours()

    def get_colours(self):
        attractor_colour = []
        self.random_colour(attractor_colour)
        self.append_colour_array(attractor_colour)

    def append_colour_array(self, attractor_colour):
        for i in range(0, 5):
            self.attractors.append(Lorenz())
            self.attractors[i].initialXvalue = random.uniform(-4, 4)
            self.attractors[i].PixelColour = attractor_colour[i]
            self.attractors[i].solve_system()

    def random_colour(self, attractor_colour):
        for each_attractor in range(0, 5):
            random_colours = (
                random.randint(0, 255),
                random.randint(0, 255),
                random.randint(0, 255)
            )
            attractor_colour.append(random_colours)

    def on_event(self, event):
        if event.type == pygame.QUIT:
            self.isRunning = False

    def on_loop(self):
        for each_time in self.attractors:
            each_time.step_function()

    def on_render(self):
        for each_attractor in self.attractors:
            LineSegment = each_attractor.DrawingFunction(
                self.ParametricSurface)
            pygame.display.update(LineSegment)

    def on_execute(self):
        if self.on_init() == False:
            self.isRunning = False
        while self.isRunning:
            for event in pygame.event.get():
                self.on_event(event)
            self.on_loop()
            self.on_render()
            self.fpsClock.tick(120)
            self.count += 1
        pygame.quit()

if __name__ == '__main__':
    t = LorenzApplication()
    t.on_execute()
