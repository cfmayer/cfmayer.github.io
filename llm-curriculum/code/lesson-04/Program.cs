// Lesson 4. Backpropagation on XOR, scalar form and matrix form.
// Run from this folder: dotnet run
// Optional picture data: dotnet run -- --dump dump.txt

using System.Globalization;

CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;

// Negative zero prints as "-0". Treat every zero as plain 0 so the steps stay readable.
string F(double x) => (x == 0 ? 0 : x).ToString("0.######", CultureInfo.InvariantCulture);
string F6(double x) => (x == 0 ? 0 : x).ToString("0.000000", CultureInfo.InvariantCulture);

const double LearningRate = 0.5;
const int Epochs = 100;

// Four XOR examples. The first row is the one we update by hand.
double[] input1 = [1, 0, 0, 1];
double[] input2 = [0, 1, 0, 1];
double[] target = [1, 1, 0, 0];

double Relu(double z) => z > 0 ? z : 0;
double ReluSlope(double z) => z > 0 ? 1 : 0;

// Initial weights. Chosen so the first update uses short decimals.
double w00 = 0.5, w01 = 0.5, b0 = 0.5;
double w10 = -0.5, w11 = 0.5, b1 = 1;
double v0 = 0.5, v1 = 0.5, bOut = 0;

double start00 = w00, start01 = w01, startb0 = b0;
double start10 = w10, start11 = w11, startb1 = b1;
double startv0 = v0, startv1 = v1, startbOut = bOut;

Console.WriteLine("Initial weights");
Console.WriteLine("  hidden 0: w1 = " + F(w00) + ", w2 = " + F(w01) + ", bias = " + F(b0));
Console.WriteLine("  hidden 1: w1 = " + F(w10) + ", w2 = " + F(w11) + ", bias = " + F(b1));
Console.WriteLine("  output:   v0 = " + F(v0) + ", v1 = " + F(v1) + ", bias = " + F(bOut));
Console.WriteLine("  learning rate = " + F(LearningRate));

Console.WriteLine("One update on input (1, 0), target 1");
double x1 = 1;
double x2 = 0;
double t = 1;

double prod00 = w00 * x1;
double prod01 = w01 * x2;
double z0 = prod00 + prod01 + b0;
double a0 = Relu(z0);
double prod10 = w10 * x1;
double prod11 = w11 * x2;
double z1 = prod10 + prod11 + b1;
double a1 = Relu(z1);
double term0 = v0 * a0;
double term1 = v1 * a1;
double y = term0 + term1 + bOut;
double diff = y - t;
double square = diff * diff;
double loss = 0.5 * square;

Console.WriteLine("  forward, hidden 0");
Console.WriteLine("    " + F(w00) + " * " + F(x1) + " = " + F(prod00));
Console.WriteLine("    " + F(w01) + " * " + F(x2) + " = " + F(prod01));
Console.WriteLine("    z0 = " + F(prod00) + " + " + F(prod01) + " + " + F(b0) + " = " + F(z0));
Console.WriteLine("    ReLU slope = " + F(ReluSlope(z0)));
Console.WriteLine("    a0 = ReLU(z0) = " + F(a0));
Console.WriteLine("  forward, hidden 1");
Console.WriteLine("    " + F(w10) + " * " + F(x1) + " = " + F(prod10));
Console.WriteLine("    " + F(w11) + " * " + F(x2) + " = " + F(prod11));
Console.WriteLine("    z1 = " + F(prod10) + " + " + F(prod11) + " + " + F(b1) + " = " + F(z1));
Console.WriteLine("    ReLU slope = " + F(ReluSlope(z1)));
Console.WriteLine("    a1 = ReLU(z1) = " + F(a1));
Console.WriteLine("  forward, output");
Console.WriteLine("    " + F(v0) + " * " + F(a0) + " = " + F(term0));
Console.WriteLine("    " + F(v1) + " * " + F(a1) + " = " + F(term1));
Console.WriteLine("    y = " + F(term0) + " + " + F(term1) + " + " + F(bOut) + " = " + F(y));
Console.WriteLine("  loss");
Console.WriteLine("    prediction - target = " + F(y) + " - " + F(t) + " = " + F(diff));
Console.WriteLine("    square = " + F(square));
Console.WriteLine("    loss = 0.5 * " + F(square) + " = " + F(loss));

double slopeOut = diff;
double slope0 = ReluSlope(z0);
double slope1 = ReluSlope(z1);
double d0 = slopeOut * v0 * slope0;
double d1 = slopeOut * v1 * slope1;
double g00 = d0 * x1;
double g01 = d0 * x2;
double gb0 = d0;
double g10 = d1 * x1;
double g11 = d1 * x2;
double gb1 = d1;
double gv0 = slopeOut * a0;
double gv1 = slopeOut * a1;
double gbOut = slopeOut;

Console.WriteLine("  slopes");
Console.WriteLine("    dL/dy = " + F(slopeOut));
Console.WriteLine("    delta0 = " + F(slopeOut) + " * " + F(v0) + " * " + F(slope0) + " = " + F(d0));
Console.WriteLine("    delta1 = " + F(slopeOut) + " * " + F(v1) + " * " + F(slope1) + " = " + F(d1));
Console.WriteLine("    slope of w00 = delta0 * x1 = " + F(d0) + " * " + F(x1) + " = " + F(g00));
Console.WriteLine("    slope of w01 = delta0 * x2 = " + F(d0) + " * " + F(x2) + " = " + F(g01));
Console.WriteLine("    slope of b0 = " + F(gb0));
Console.WriteLine("    slope of w10 = delta1 * x1 = " + F(d1) + " * " + F(x1) + " = " + F(g10));
Console.WriteLine("    slope of w11 = delta1 * x2 = " + F(d1) + " * " + F(x2) + " = " + F(g11));
Console.WriteLine("    slope of b1 = " + F(gb1));
Console.WriteLine("    slope of v0 = dL/dy * a0 = " + F(slopeOut) + " * " + F(a0) + " = " + F(gv0));
Console.WriteLine("    slope of v1 = dL/dy * a1 = " + F(slopeOut) + " * " + F(a1) + " = " + F(gv1));
Console.WriteLine("    slope of output bias = " + F(gbOut));

double StepWeight(double old, double slope)
{
    double change = LearningRate * slope;
    return old - change;
}

double n00 = StepWeight(w00, g00);
double n01 = StepWeight(w01, g01);
double nb0 = StepWeight(b0, gb0);
double n10 = StepWeight(w10, g10);
double n11 = StepWeight(w11, g11);
double nb1 = StepWeight(b1, gb1);
double nv0 = StepWeight(v0, gv0);
double nv1 = StepWeight(v1, gv1);
double nbOut = StepWeight(bOut, gbOut);

void ShowUpdate(string name, double old, double slope, double updated)
{
    double change = LearningRate * slope;
    Console.WriteLine("    " + name);
    Console.WriteLine("      old = " + F(old));
    Console.WriteLine("      learning rate * slope = " + F(LearningRate) + " * " + F(slope) + " = " + F(change));
    Console.WriteLine("      new = " + F(old) + " - (" + F(change) + ") = " + F(updated));
}

Console.WriteLine("  updates");
ShowUpdate("w00", w00, g00, n00);
ShowUpdate("w01", w01, g01, n01);
ShowUpdate("b0", b0, gb0, nb0);
ShowUpdate("w10", w10, g10, n10);
ShowUpdate("w11", w11, g11, n11);
ShowUpdate("b1", b1, gb1, nb1);
ShowUpdate("v0", v0, gv0, nv0);
ShowUpdate("v1", v1, gv1, nv1);
ShowUpdate("output bias", bOut, gbOut, nbOut);

// Train from the original weights. The first example repeats the hand update.
w00 = start00; w01 = start01; b0 = startb0;
w10 = start10; w11 = start11; b1 = startb1;
v0 = startv0; v1 = startv1; bOut = startbOut;

var twoLoss = new List<double>();
bool firstMatched = false;

Console.WriteLine("Training two hidden neurons");
Console.WriteLine("  epochs = " + Epochs);
for (int epoch = 0; epoch < Epochs; epoch++)
{
    double total = 0;
    for (int n = 0; n < 4; n++)
    {
        double xx1 = input1[n];
        double xx2 = input2[n];
        double tt = target[n];
        double zz0 = w00 * xx1 + w01 * xx2 + b0;
        double aa0 = Relu(zz0);
        double zz1 = w10 * xx1 + w11 * xx2 + b1;
        double aa1 = Relu(zz1);
        double yy = v0 * aa0 + v1 * aa1 + bOut;
        double err = yy - tt;
        total += 0.5 * err * err;

        double dd0 = err * v0 * ReluSlope(zz0);
        double dd1 = err * v1 * ReluSlope(zz1);
        double sg00 = dd0 * xx1;
        double sg01 = dd0 * xx2;
        double sg10 = dd1 * xx1;
        double sg11 = dd1 * xx2;
        double sgv0 = err * aa0;
        double sgv1 = err * aa1;

        w00 -= LearningRate * sg00;
        w01 -= LearningRate * sg01;
        b0 -= LearningRate * dd0;
        w10 -= LearningRate * sg10;
        w11 -= LearningRate * sg11;
        b1 -= LearningRate * dd1;
        v0 -= LearningRate * sgv0;
        v1 -= LearningRate * sgv1;
        bOut -= LearningRate * err;

        if (epoch == 0 && n == 0)
        {
            firstMatched =
                w00 == n00 && w01 == n01 && b0 == nb0 &&
                w10 == n10 && w11 == n11 && b1 == nb1 &&
                v0 == nv0 && v1 == nv1 && bOut == nbOut;
        }
    }

    twoLoss.Add(total / 4.0);
}

Console.WriteLine("  first training update matches the hand update: " + (firstMatched ? "yes" : "no"));
for (int epoch = 0; epoch < Epochs; epoch++)
{
    if (epoch < 6 || epoch % 10 == 0 || epoch == Epochs - 1)
    {
        Console.WriteLine("  epoch " + epoch + "  average loss " + F6(twoLoss[epoch]));
    }
}

Console.WriteLine("Final weights");
Console.WriteLine("  hidden 0: w1 = " + F6(w00) + ", w2 = " + F6(w01) + ", bias = " + F6(b0));
Console.WriteLine("  hidden 1: w1 = " + F6(w10) + ", w2 = " + F6(w11) + ", bias = " + F6(b1));
Console.WriteLine("  output:   v0 = " + F6(v0) + ", v1 = " + F6(v1) + ", bias = " + F6(bOut));

bool twoOk = true;
Console.WriteLine("Final predictions (class 1 when prediction >= 0.5)");
for (int n = 0; n < 4; n++)
{
    double xx1 = input1[n];
    double xx2 = input2[n];
    double zz0 = w00 * xx1 + w01 * xx2 + b0;
    double aa0 = Relu(zz0);
    double zz1 = w10 * xx1 + w11 * xx2 + b1;
    double aa1 = Relu(zz1);
    double yy = v0 * aa0 + v1 * aa1 + bOut;
    int cls = yy >= 0.5 ? 1 : 0;
    int want = target[n] >= 0.5 ? 1 : 0;
    if (cls != want) twoOk = false;
    Console.WriteLine(
        "  (" + F(xx1) + ", " + F(xx2) + ") target " + F(target[n]) +
        "  prediction " + F6(yy) +
        "  hidden " + F6(aa0) + " " + F6(aa1) +
        "  class " + cls);
}
Console.WriteLine(twoOk
    ? "All four XOR examples are correct."
    : "Training did not separate all four points.");

// A single linear neuron, for the comparison curve. Smaller step, still no solution.
double s1 = 0.5, s2 = 0.5, sb = 0.5;
const double OneLearningRate = 0.1;
var oneLoss = new List<double>();
Console.WriteLine("Training one linear neuron");
Console.WriteLine("  learning rate = " + F(OneLearningRate));
Console.WriteLine("  epochs = " + Epochs);
for (int epoch = 0; epoch < Epochs; epoch++)
{
    double total = 0;
    for (int n = 0; n < 4; n++)
    {
        double yy = s1 * input1[n] + s2 * input2[n] + sb;
        double err = yy - target[n];
        total += 0.5 * err * err;
        s1 -= OneLearningRate * err * input1[n];
        s2 -= OneLearningRate * err * input2[n];
        sb -= OneLearningRate * err;
    }
    oneLoss.Add(total / 4.0);
}
for (int epoch = 0; epoch < Epochs; epoch++)
{
    if (epoch < 6 || epoch % 10 == 0 || epoch == Epochs - 1)
    {
        Console.WriteLine("  epoch " + epoch + "  average loss " + F6(oneLoss[epoch]));
    }
}
Console.WriteLine("One-neuron predictions");
bool oneOk = true;
for (int n = 0; n < 4; n++)
{
    double yy = s1 * input1[n] + s2 * input2[n] + sb;
    int cls = yy >= 0.5 ? 1 : 0;
    int want = target[n] >= 0.5 ? 1 : 0;
    if (cls != want) oneOk = false;
    Console.WriteLine(
        "  (" + F(input1[n]) + ", " + F(input2[n]) + ") target " + F(target[n]) +
        "  prediction " + F6(yy) + "  class " + cls);
}
Console.WriteLine(oneOk
    ? "The single neuron separated all four points."
    : "The single neuron did not learn XOR.");

Console.WriteLine("Weight decay side calculation");
double lambda = 0.1;
double weight = 0.5;
double penaltyGrad = lambda * weight;
Console.WriteLine("  lambda = " + F(lambda));
Console.WriteLine("  w = " + F(weight));
Console.WriteLine("  lambda * w = " + F(penaltyGrad));

Console.WriteLine("Matrix form of the hand update");
Matrix mW = Matrix.FromRows([0.5, 0.5], [-0.5, 0.5]);
Matrix mX = Matrix.FromRows([1], [0]);
Matrix mA = Matrix.FromRows([1], [0.5]);
Matrix mV = Matrix.FromRows([0.5, 0.5]);
Matrix mUp = Matrix.FromRows([-0.25]);
Matrix mVGrad = mUp.Multiply(mA.Transpose());
Matrix mDelta = mV.Transpose().Multiply(mUp);
Matrix mWGrad = mDelta.Multiply(mX.Transpose());
Console.WriteLine("  dV = " + F(mVGrad.At(0, 0)) + "  " + F(mVGrad.At(0, 1)));
Console.WriteLine("  delta = " + F(mDelta.At(0, 0)) + "  " + F(mDelta.At(1, 0)));
Console.WriteLine("  dW row 0 = " + F(mWGrad.At(0, 0)) + "  " + F(mWGrad.At(0, 1)));
Console.WriteLine("  dW row 1 = " + F(mWGrad.At(1, 0)) + "  " + F(mWGrad.At(1, 1)));
Matrix mNew = mW.Subtract(mWGrad.Scale(0.5));
Console.WriteLine("  new W row 0 = " + F(mNew.At(0, 0)) + "  " + F(mNew.At(0, 1)));
Console.WriteLine("  new W row 1 = " + F(mNew.At(1, 0)) + "  " + F(mNew.At(1, 1)));
bool matrixMatch = mVGrad.At(0, 0) == -0.25 && mVGrad.At(0, 1) == -0.125
    && mDelta.At(0, 0) == -0.125 && mDelta.At(1, 0) == -0.125
    && mNew.At(0, 0) == 0.5625 && mNew.At(1, 0) == -0.4375;
Console.WriteLine("  matrix form matches the scalar update: " + (matrixMatch ? "yes" : "no"));

string? dumpPath = null;
for (int i = 0; i < args.Length; i++)
{
    if (args[i] == "--dump" && i + 1 < args.Length)
    {
        dumpPath = args[i + 1];
    }
}

if (dumpPath is not null)
{
    var lines = new List<string>();
    lines.Add("TWO");
    foreach (double value in twoLoss) lines.Add(F6(value));
    lines.Add("ONE");
    foreach (double value in oneLoss) lines.Add(F6(value));
    lines.Add("WEIGHTS");
    lines.Add(F6(w00) + " " + F6(w01) + " " + F6(b0));
    lines.Add(F6(w10) + " " + F6(w11) + " " + F6(b1));
    lines.Add(F6(v0) + " " + F6(v1) + " " + F6(bOut));
    const int cells = 31;
    lines.Add("GRID " + cells);
    for (int row = 0; row < cells; row++)
    {
        double xx2 = -0.25 + (1.5 * row / (cells - 1));
        var rowText = new List<string>();
        for (int col = 0; col < cells; col++)
        {
            double xx1 = -0.25 + (1.5 * col / (cells - 1));
            double aa0 = Relu(w00 * xx1 + w01 * xx2 + b0);
            double aa1 = Relu(w10 * xx1 + w11 * xx2 + b1);
            double yy = v0 * aa0 + v1 * aa1 + bOut;
            rowText.Add(F6(yy));
        }
        lines.Add(string.Join(" ", rowText));
    }
    File.WriteAllLines(dumpPath, lines);
    Console.WriteLine("Wrote " + dumpPath);
}
