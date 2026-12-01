// Lesson 1. A neuron: affine pre-activation, ReLU, sigmoid, and derivatives.
// Run from this folder: dotnet run

using System.Globalization;

CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;

string F(double x) => x.ToString("0.######", CultureInfo.InvariantCulture);
string F6(double x) => x.ToString("0.000000", CultureInfo.InvariantCulture);

double Relu(double z) => z > 0 ? z : 0;

void Forward(string name, double x1, double x2, double w1, double w2, double bias)
{
    double product1 = x1 * w1;
    double product2 = x2 * w2;
    double productSum = product1 + product2;
    double z = productSum + bias;
    double output = Relu(z);

    Console.WriteLine(name);
    Console.WriteLine("  " + F(x1) + " * " + F(w1) + " = " + F(product1));
    Console.WriteLine("  " + F(x2) + " * " + F(w2) + " = " + F(product2));
    Console.WriteLine("  sum of products = " + F(productSum));
    Console.WriteLine("  z = " + F(productSum) + " + " + F(bias) + " = " + F(z));
    Console.WriteLine("  ReLU(" + F(z) + ") = " + F(output));
}

Console.WriteLine("Neuron A (ReLU stays on)");
Forward("  inputs 2 and 1, weights 0.5 and -0.4, bias 0.3", 2, 1, 0.5, -0.4, 0.3);

Console.WriteLine("Neuron B (ReLU turns off)");
Forward("  inputs 1 and 2, weights 0.5 and -1, bias 0.5", 1, 2, 0.5, -1, 0.5);

Console.WriteLine("Sigmoid");
double[] samples = [0, 1, -1];
foreach (double z in samples)
{
    double e = Math.Exp(-z);
    double y = 1.0 / (1.0 + e);
    Console.WriteLine("  z = " + F(z));
    Console.WriteLine("    e^(-z) = " + F6(e));
    Console.WriteLine("    1 + e^(-z) = " + F6(1.0 + e));
    Console.WriteLine("    sigmoid(z) = " + F6(y));
    Console.WriteLine("    sigma * (1 - sigma) = " + F6(y * (1.0 - y)));
}

double epsilon = 0.001;
double zCheck = 1;
double sigmaAt = 1.0 / (1.0 + Math.Exp(-zCheck));
double sigmaNext = 1.0 / (1.0 + Math.Exp(-(zCheck + epsilon)));
double quotient = (sigmaNext - sigmaAt) / epsilon;
Console.WriteLine("Finite difference");
Console.WriteLine("  epsilon = " + F(epsilon));
Console.WriteLine("  sigma(1) = " + F6(sigmaAt));
Console.WriteLine("  sigma(1 + epsilon) = " + F6(sigmaNext));
Console.WriteLine("  quotient = " + F6(quotient));
Console.WriteLine("  exact derivative = " + F6(sigmaAt * (1.0 - sigmaAt)));

double alpha = 0.1;
double zNeg = -1;
Console.WriteLine("Leaky ReLU");
Console.WriteLine("  alpha = " + F(alpha));
Console.WriteLine("  z = " + F(zNeg));
Console.WriteLine("  alpha * z = " + F(alpha * zNeg));
