// Lesson 3. A layer of neurons, then a neuron that reads those outputs.
// Run from this folder: dotnet run

using System.Globalization;

CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;

string F(double x) => x.ToString("0.######", CultureInfo.InvariantCulture);

double Relu(double z) => z > 0 ? z : 0;

double x1 = 1;
double x2 = 2;
Console.WriteLine("Inputs");
Console.WriteLine("  x1 = " + F(x1));
Console.WriteLine("  x2 = " + F(x2));

// Hidden neuron h, weights on x1 and x2, then bias.
(double z, double a) Hidden(double w1, double w2, double bias)
{
    double product1 = x1 * w1;
    double product2 = x2 * w2;
    double z = product1 + product2 + bias;
    return (z, Relu(z));
}

void Show(string name, double w1, double w2, double bias, double z, double a)
{
    Console.WriteLine(name);
    Console.WriteLine("  " + F(x1) + " * " + F(w1) + " = " + F(x1 * w1));
    Console.WriteLine("  " + F(x2) + " * " + F(w2) + " = " + F(x2 * w2));
    Console.WriteLine("  z = " + F(x1 * w1) + " + " + F(x2 * w2) + " + " + F(bias) + " = " + F(z));
    Console.WriteLine("  ReLU(z) = " + F(a));
}

(double z1, double a1) = Hidden(1, 0, 0);
(double z2, double a2) = Hidden(0, 1, -3);
(double z3, double a3) = Hidden(0.5, 0.5, 0);

Console.WriteLine("Hidden layer (three neurons, same inputs)");
Show("  neuron H1, weights 1 and 0, bias 0", 1, 0, 0, z1, a1);
Show("  neuron H2, weights 0 and 1, bias -3", 0, 1, -3, z2, a2);
Show("  neuron H3, weights 0.5 and 0.5, bias 0", 0.5, 0.5, 0, z3, a3);

Console.WriteLine("Output neuron (reads H1, H2, H3)");
double ow1 = 2;
double ow2 = 5;
double ow3 = -1;
double ob = 1;
double p1 = a1 * ow1;
double p2 = a2 * ow2;
double p3 = a3 * ow3;
double oz = p1 + p2 + p3 + ob;
double output = Relu(oz);
Console.WriteLine("  " + F(a1) + " * " + F(ow1) + " = " + F(p1));
Console.WriteLine("  " + F(a2) + " * " + F(ow2) + " = " + F(p2));
Console.WriteLine("  " + F(a3) + " * " + F(ow3) + " = " + F(p3));
Console.WriteLine("  z = " + F(p1) + " + " + F(p2) + " + " + F(p3) + " + " + F(ob) + " = " + F(oz));
Console.WriteLine("  ReLU(z) = " + F(output));
Console.WriteLine("H2 contributed " + F(p2) + " because its output was " + F(a2) + ".");
