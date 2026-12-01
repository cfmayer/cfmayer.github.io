// Lesson 6. Matrices, and a whole layer in one multiply.
// Run from this folder: dotnet run

using System.Globalization;

CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;

string F(double x) => Matrix.F(x);

double Relu(double z) => z > 0 ? z : 0;
double ReluSlope(double z) => z > 0 ? 1 : 0;

void Products(string label, Matrix left, Matrix right, int col)
{
    Console.WriteLine(label);
    for (int row = 0; row < left.Rows; row++)
    {
        double sum = 0;
        for (int k = 0; k < left.Cols; k++)
        {
            double prod = left.At(row, k) * right.At(k, col);
            sum += prod;
            Console.WriteLine(
                "  row " + row + ": " + F(left.At(row, k)) + " * " + F(right.At(k, col)) + " = " + F(prod));
        }
        Console.WriteLine("  row " + row + " sum = " + F(sum));
    }
}

void Shapes(Matrix left, Matrix right)
{
    Console.WriteLine("  " + left.ShapeText() + " times " + right.ShapeText());
    if (left.LinesUpWith(right))
    {
        Console.WriteLine("  inner " + left.Cols + " matches " + right.Rows);
        Console.WriteLine("  result shape " + left.Rows + "x" + right.Cols);
    }
    else
    {
        Console.WriteLine("  inner " + left.Cols + " and " + right.Rows + " differ");
        Console.WriteLine("  no product");
    }
}

bool Same(Matrix a, Matrix b)
{
    if (a.Rows != b.Rows || a.Cols != b.Cols) return false;
    for (int row = 0; row < a.Rows; row++)
    {
        for (int col = 0; col < a.Cols; col++)
        {
            if (a.At(row, col) != b.At(row, col)) return false;
        }
    }
    return true;
}

Console.WriteLine("Dot product");
Console.WriteLine("  weight 1 * input 1 = " + F(1 * 1.0));
Console.WriteLine("  weight 0 * input 2 = " + F(0 * 2.0));
Console.WriteLine("  dot product = " + F(1 * 1.0 + 0 * 2.0));

// Lesson 3 hidden layer. Each row of W is one neuron.
Matrix hiddenW = Matrix.FromRows(
    [1, 0],
    [0, 1],
    [0.5, 0.5]);
Matrix x = Matrix.FromRows(
    [1],
    [2]);
Matrix hiddenBias = Matrix.FromRows(
    [0],
    [-3],
    [0]);

Console.WriteLine("Hidden layer, one matrix times one vector");
hiddenW.Write("W");
x.Write("x");
Products("products", hiddenW, x, 0);
Matrix wx = hiddenW.Multiply(x);
wx.Write("Wx");
hiddenBias.Write("bias");
Matrix zHidden = wx.Add(hiddenBias);
Console.WriteLine("z = Wx + bias");
for (int row = 0; row < zHidden.Rows; row++)
{
    double left = wx.At(row, 0);
    double bias = hiddenBias.At(row, 0);
    string biasText = bias < 0 ? "(" + F(bias) + ")" : F(bias);
    Console.WriteLine("  " + F(left) + " + " + biasText + " = " + F(zHidden.At(row, 0)));
}
Matrix aHidden = zHidden.Map(Relu);
Console.WriteLine("ReLU, element by element");
for (int row = 0; row < aHidden.Rows; row++)
{
    Console.WriteLine("  ReLU(" + F(zHidden.At(row, 0)) + ") = " + F(aHidden.At(row, 0)));
}
Matrix lesson3Hidden = Matrix.FromRows([1], [0], [1.5]);
Console.WriteLine("matches lesson 3 hidden outputs: " + (Same(aHidden, lesson3Hidden) ? "yes" : "no"));

Matrix outputW = Matrix.FromRows([2, 5, -1]);
Matrix outputBias = Matrix.FromRows([1]);
Console.WriteLine("Output layer");
outputW.Write("W");
aHidden.Write("a");
Products("products", outputW, aHidden, 0);
Matrix outputWx = outputW.Multiply(aHidden);
double outputZ = outputWx.At(0, 0) + outputBias.At(0, 0);
Console.WriteLine("  " + F(outputWx.At(0, 0)) + " + " + F(outputBias.At(0, 0)) + " = " + F(outputZ));
Console.WriteLine("  ReLU(" + F(outputZ) + ") = " + F(Relu(outputZ)));
Console.WriteLine("matches lesson 3 network output: " + (Relu(outputZ) == 1.5 ? "yes" : "no"));
Console.WriteLine("multiplications for one input = " + (hiddenW.Rows * hiddenW.Cols));

Console.WriteLine("Batch of two columns");
Matrix batch = Matrix.FromRows(
    [1, 0],
    [2, 1]);
batch.Write("X");
Matrix batchWx = hiddenW.Multiply(batch);
for (int col = 0; col < batch.Cols; col++)
{
    Products("column " + col, hiddenW, batch, col);
}
Matrix batchZ = batchWx.AddToEachColumn(hiddenBias);
batchZ.Write("z = WX + bias");
Matrix batchA = batchZ.Map(Relu);
batchA.Write("ReLU");
int batchMultiplies = hiddenW.Rows * hiddenW.Cols * batch.Cols;
Console.WriteLine("multiplications = " + hiddenW.Rows + " * " + hiddenW.Cols + " * " + batch.Cols + " = " + batchMultiplies);

Console.WriteLine("Shapes");
Shapes(hiddenW, x);
Matrix bad = Matrix.FromRows([1], [2], [3]);
Shapes(hiddenW, bad);
Shapes(hiddenW, batch);

Console.WriteLine("XOR forward, matrix form");
Matrix xorW = Matrix.FromRows(
    [0.5, 0.5],
    [-0.5, 0.5]);
Matrix xorBias = Matrix.FromRows(
    [0.5],
    [1]);
Matrix xorX = Matrix.FromRows(
    [1],
    [0]);
xorW.Write("hidden W");
xorX.Write("x");
Products("hidden products", xorW, xorX, 0);
Matrix xorWx = xorW.Multiply(xorX);
Matrix xorZ = xorWx.Add(xorBias);
Console.WriteLine("z = Wx + bias");
Console.WriteLine("  " + F(xorWx.At(0, 0)) + " + " + F(xorBias.At(0, 0)) + " = " + F(xorZ.At(0, 0)));
Console.WriteLine("  " + F(xorWx.At(1, 0)) + " + " + F(xorBias.At(1, 0)) + " = " + F(xorZ.At(1, 0)));
Matrix xorA = xorZ.Map(Relu);
Console.WriteLine("ReLU");
Console.WriteLine("  ReLU(" + F(xorZ.At(0, 0)) + ") = " + F(xorA.At(0, 0)));
Console.WriteLine("  ReLU(" + F(xorZ.At(1, 0)) + ") = " + F(xorA.At(1, 0)));
Matrix xorV = Matrix.FromRows([0.5, 0.5]);
Matrix xorOutBias = Matrix.FromRows([0]);
Products("output products", xorV, xorA, 0);
double outP0 = xorV.At(0, 0) * xorA.At(0, 0);
double outP1 = xorV.At(0, 1) * xorA.At(1, 0);
double y = outP0 + outP1 + xorOutBias.At(0, 0);
Console.WriteLine("  y = " + F(outP0) + " + " + F(outP1) + " + " + F(xorOutBias.At(0, 0)) + " = " + F(y));
double target = 1;
double dLdY = y - target;
double loss = 0.5 * dLdY * dLdY;
Console.WriteLine("  prediction - target = " + F(y) + " - " + F(target) + " = " + F(dLdY));
Console.WriteLine("  loss = 0.5 * " + F(dLdY * dLdY) + " = " + F(loss));
Console.WriteLine("matches lesson 4 forward: " + (y == 0.75 && loss == 0.03125 ? "yes" : "no"));

Console.WriteLine("XOR backward, matrix form");
Matrix upstream = Matrix.FromRows([dLdY]);
upstream.Write("dL/dy");
Matrix aT = xorA.Transpose();
aT.Write("a transpose");
Matrix vGrad = upstream.Multiply(aT);
Console.WriteLine("gradient of V = dL/dy times a transpose");
Console.WriteLine("  " + F(dLdY) + " * " + F(xorA.At(0, 0)) + " = " + F(vGrad.At(0, 0)));
Console.WriteLine("  " + F(dLdY) + " * " + F(xorA.At(1, 0)) + " = " + F(vGrad.At(0, 1)));
Matrix vT = xorV.Transpose();
vT.Write("V transpose");
Matrix hiddenSignal = vT.Multiply(upstream);
Console.WriteLine("V transpose times dL/dy");
Console.WriteLine("  " + F(vT.At(0, 0)) + " * " + F(dLdY) + " = " + F(hiddenSignal.At(0, 0)));
Console.WriteLine("  " + F(vT.At(1, 0)) + " * " + F(dLdY) + " = " + F(hiddenSignal.At(1, 0)));
Matrix slopes = xorZ.Map(ReluSlope);
slopes.Write("ReLU slopes");
Matrix delta = hiddenSignal.MultiplyElements(slopes);
Console.WriteLine("element-wise with the ReLU slopes");
Console.WriteLine("  " + F(hiddenSignal.At(0, 0)) + " * " + F(slopes.At(0, 0)) + " = " + F(delta.At(0, 0)));
Console.WriteLine("  " + F(hiddenSignal.At(1, 0)) + " * " + F(slopes.At(1, 0)) + " = " + F(delta.At(1, 0)));
Matrix xT = xorX.Transpose();
xT.Write("x transpose");
Matrix wGrad = delta.Multiply(xT);
Console.WriteLine("gradient of W = delta times x transpose");
for (int row = 0; row < wGrad.Rows; row++)
{
    for (int col = 0; col < wGrad.Cols; col++)
    {
        Console.WriteLine(
            "  row " + row + " col " + col + ": " +
            F(delta.At(row, 0)) + " * " + F(xT.At(0, col)) + " = " + F(wGrad.At(row, col)));
    }
}

double rate = 0.5;
Matrix newW = xorW.Subtract(wGrad.Scale(rate));
Matrix newBias = xorBias.Subtract(delta.Scale(rate));
Matrix newV = xorV.Subtract(vGrad.Scale(rate));
Matrix newOutBias = xorOutBias.Subtract(upstream.Scale(rate));
Console.WriteLine("updated hidden W");
for (int row = 0; row < newW.Rows; row++)
{
    for (int col = 0; col < newW.Cols; col++)
    {
        double change = rate * wGrad.At(row, col);
        Console.WriteLine(
            "  row " + row + " col " + col + ": " +
            F(xorW.At(row, col)) + " - (" + F(change) + ") = " + F(newW.At(row, col)));
    }
}
Console.WriteLine("updated hidden bias");
for (int row = 0; row < newBias.Rows; row++)
{
    double change = rate * delta.At(row, 0);
    Console.WriteLine(
        "  " + F(xorBias.At(row, 0)) + " - (" + F(change) + ") = " + F(newBias.At(row, 0)));
}
Console.WriteLine("updated V");
for (int col = 0; col < newV.Cols; col++)
{
    double change = rate * vGrad.At(0, col);
    Console.WriteLine(
        "  " + F(xorV.At(0, col)) + " - (" + F(change) + ") = " + F(newV.At(0, col)));
}
double outChange = rate * upstream.At(0, 0);
Console.WriteLine(
    "updated output bias: " + F(0) + " - (" + F(outChange) + ") = " + F(newOutBias.At(0, 0)));

Matrix expectW = Matrix.FromRows([0.5625, 0.5], [-0.4375, 0.5]);
Matrix expectB = Matrix.FromRows([0.5625], [1.0625]);
Matrix expectV = Matrix.FromRows([0.625, 0.5625]);
bool xorMatch = Same(newW, expectW) && Same(newBias, expectB) && Same(newV, expectV) && newOutBias.At(0, 0) == 0.125;
Console.WriteLine("matches lesson 4 update: " + (xorMatch ? "yes" : "no"));

Console.WriteLine("Parameter counts");
int hiddenParams = hiddenW.Rows * hiddenW.Cols + hiddenBias.Rows;
int outputParams = outputW.Rows * outputW.Cols + outputBias.Rows;
Console.WriteLine("  lesson 3 hidden weights = " + hiddenW.Rows + " * " + hiddenW.Cols + " = " + (hiddenW.Rows * hiddenW.Cols));
Console.WriteLine("  lesson 3 hidden biases = " + hiddenBias.Rows);
Console.WriteLine("  lesson 3 hidden parameters = " + hiddenParams);
Console.WriteLine("  lesson 3 output parameters = " + outputParams);
Console.WriteLine("  lesson 3 total = " + (hiddenParams + outputParams));
int xorParams = xorW.Rows * xorW.Cols + xorBias.Rows + xorV.Rows * xorV.Cols + 1;
Console.WriteLine("  XOR parameters = " + xorParams);

long width = 4096;
long squareWeights = width * width;
long squareBiases = width;
long squareParams = squareWeights + squareBiases;
Console.WriteLine("  4096 * 4096 = " + squareWeights);
Console.WriteLine("  biases = " + squareBiases);
Console.WriteLine("  one layer parameters = " + squareParams);
Console.WriteLine("  multiplications for one input = " + squareWeights);

long layers = 64;
long stackWeights = layers * squareWeights;
long stackBiases = layers * squareBiases;
long stackParams = stackWeights + stackBiases;
Console.WriteLine("  64 * " + squareWeights + " = " + stackWeights);
Console.WriteLine("  64 * " + squareBiases + " = " + stackBiases);
Console.WriteLine("  64-layer parameters = " + stackParams);
Console.WriteLine("  multiplications for one input through 64 layers = " + stackWeights);

Console.WriteLine("Growth of a square layer, weights only");
int[] widths = [4, 16, 64, 256, 1024, 4096];
foreach (int n in widths)
{
    long count = (long)n * n;
    Console.WriteLine("  width " + n + " weights " + count);
}
