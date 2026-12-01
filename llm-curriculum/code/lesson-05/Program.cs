// Lesson 5. Next-token model. Softmax gradient is p - y.
// Run from this folder: dotnet run
// Optional picture data: dotnet run -- --dump dump.txt

using System.Globalization;

CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;

// Negative zero prints as "-0". Treat every zero as plain 0 so the steps stay readable.
string F(double x) => (x == 0 ? 0 : x).ToString("0.######", CultureInfo.InvariantCulture);
string F6(double x) => (x == 0 ? 0 : x).ToString("0.000000", CultureInfo.InvariantCulture);

string[] words = ["the", "cat", "dog", "sat"];
const int Vocab = 4;
const int Dim = 2;
const double LearningRate = 0.5;
const int Epochs = 40;

// Rows are tokens. Columns are the two embedding numbers.
double[][] embedding =
[
    [0.10, 0.20],
    [0.30, 0.40],
    [0.50, 0.60],
    [0.70, 0.80],
];

// Rows are next-token scores. Columns match the embedding.
double[][] outputWeights =
[
    [0.10, 0.00],
    [0.00, 0.10],
    [0.10, 0.10],
    [0.20, 0.00],
];
double[] outputBias = [0.00, 0.00, 0.00, 0.10];

// Three copies of "the cat sat", then one "the dog sat".
int[][] sentences =
[
    [0, 1, 3],
    [0, 1, 3],
    [0, 1, 3],
    [0, 2, 3],
];

double[][] CopyMatrix(double[][] source)
{
    var copy = new double[source.Length][];
    for (int row = 0; row < source.Length; row++)
    {
        copy[row] = [source[row][0], source[row][1]];
    }
    return copy;
}

double[] Scores(double[] hidden, double[][] weights, double[] bias)
{
    var scores = new double[Vocab];
    for (int token = 0; token < Vocab; token++)
    {
        scores[token] = weights[token][0] * hidden[0]
            + weights[token][1] * hidden[1]
            + bias[token];
    }
    return scores;
}

double[] Softmax(double[] scores, out double max, out double[] shifted, out double[] exps, out double sum)
{
    max = scores[0];
    for (int i = 1; i < scores.Length; i++)
    {
        if (scores[i] > max) max = scores[i];
    }

    shifted = new double[scores.Length];
    exps = new double[scores.Length];
    sum = 0;
    for (int i = 0; i < scores.Length; i++)
    {
        shifted[i] = scores[i] - max;
        exps[i] = Math.Exp(shifted[i]);
        sum += exps[i];
    }

    var probs = new double[scores.Length];
    for (int i = 0; i < scores.Length; i++)
    {
        probs[i] = exps[i] / sum;
    }
    return probs;
}

int ArgMax(double[] values)
{
    int best = 0;
    for (int i = 1; i < values.Length; i++)
    {
        if (values[i] > values[best]) best = i;
    }
    return best;
}

void PrintProbs(string label, double[] probs)
{
    Console.WriteLine(label);
    for (int i = 0; i < Vocab; i++)
    {
        Console.WriteLine("  " + words[i] + "  " + F6(probs[i]));
    }
}

// One step, from the initial weights, on cat -> sat. Does not change the arrays.
Console.WriteLine("Vocabulary");
for (int i = 0; i < Vocab; i++)
{
    Console.WriteLine("  " + i + " " + words[i]);
}

Console.WriteLine("One update on input cat, target sat");
int input = 1;
int wanted = 3;
double[] hidden = [embedding[input][0], embedding[input][1]];
Console.WriteLine("  one-hot for cat = 0 1 0 0");
Console.WriteLine("  embedding = " + F(hidden[0]) + " " + F(hidden[1]));

double[] scores = Scores(hidden, outputWeights, outputBias);
for (int token = 0; token < Vocab; token++)
{
    double part0 = outputWeights[token][0] * hidden[0];
    double part1 = outputWeights[token][1] * hidden[1];
    Console.WriteLine(
        "  score " + words[token] + " = " +
        F(outputWeights[token][0]) + " * " + F(hidden[0]) + " + " +
        F(outputWeights[token][1]) + " * " + F(hidden[1]) + " + " +
        F(outputBias[token]) + " = " + F(scores[token]));
    Console.WriteLine("    " + F(part0) + " + " + F(part1) + " + " + F(outputBias[token]));
}

double[] probs = Softmax(scores, out double maxScore, out double[] shifted, out double[] exps, out double expSum);
Console.WriteLine("  softmax");
Console.WriteLine("    max score = " + F(maxScore));
for (int token = 0; token < Vocab; token++)
{
    Console.WriteLine(
        "    " + words[token] + " shifted " + F(shifted[token]) +
        "  e^shifted " + F6(exps[token]));
}
Console.WriteLine("    sum of e^shifted = " + F6(expSum));
for (int token = 0; token < Vocab; token++)
{
    Console.WriteLine(
        "    P(" + words[token] + ") = " + F6(exps[token]) + " / " + F6(expSum) +
        " = " + F6(probs[token]));
}

double crossEntropy = -Math.Log(probs[wanted]);
Console.WriteLine("  cross-entropy = -ln(" + F6(probs[wanted]) + ") = " + F6(crossEntropy));

var dScore = new double[Vocab];
for (int token = 0; token < Vocab; token++)
{
    dScore[token] = probs[token] - (token == wanted ? 1 : 0);
    double oneHot = token == wanted ? 1 : 0;
    Console.WriteLine("  slope of score " + words[token] + " = " + F6(dScore[token]));
    Console.WriteLine("    p - y = " + F6(probs[token]) + " - " + F(oneHot) + " = " + F6(probs[token] - oneHot));
}

bool gradMatch = true;
for (int token = 0; token < Vocab; token++)
{
    double oneHot = token == wanted ? 1 : 0;
    if (dScore[token] != probs[token] - oneHot) gradMatch = false;
}
Console.WriteLine("  slopes equal p - y: " + (gradMatch ? "yes" : "no"));

double beta = 2;
var cooled = new double[Vocab];
for (int token = 0; token < Vocab; token++) cooled[token] = scores[token] / beta;
double[] coolProbs = Softmax(cooled, out _, out double[] coolShift, out double[] coolExp, out double coolSum);
Console.WriteLine("Softmax with temperature beta = 2");
Console.WriteLine("  scores divided by beta");
for (int token = 0; token < Vocab; token++)
{
    Console.WriteLine("  " + words[token] + "  " + F(scores[token]) + " / " + F(beta) + " = " + F(cooled[token]));
}
Console.WriteLine("  probabilities");
for (int token = 0; token < Vocab; token++)
{
    Console.WriteLine("  " + words[token] + "  " + F6(coolProbs[token]));
}

Console.WriteLine("  slope of the cat embedding");
for (int dim = 0; dim < Dim; dim++)
{
    double sum = 0;
    for (int token = 0; token < Vocab; token++)
    {
        double product = dScore[token] * outputWeights[token][dim];
        sum += product;
        Console.WriteLine(
            "    dim " + dim + "  " + words[token] + "  " +
            F6(dScore[token]) + " * " + F6(outputWeights[token][dim]) + " = " + F6(product));
    }
    Console.WriteLine("    dim " + dim + " sum = " + F6(sum));
}

double[] dHidden = [0, 0];
for (int token = 0; token < Vocab; token++)
{
    for (int dim = 0; dim < Dim; dim++)
    {
        dHidden[dim] += dScore[token] * outputWeights[token][dim];
    }
}

Console.WriteLine("  parameter updates (new = old - learning rate * slope)");
Console.WriteLine("  name  old  slope  change  new");

void Show(string name, double old, double slope)
{
    double change = LearningRate * slope;
    double updated = old - change;
    Console.WriteLine(
        "  " + name + "  " + F6(old) + "  " + F6(slope) + "  " + F6(change) + "  " + F6(updated));
}

for (int token = 0; token < Vocab; token++)
{
    for (int dim = 0; dim < Dim; dim++)
    {
        double slope = token == input ? dHidden[dim] : 0;
        Show("E " + words[token] + " " + dim, embedding[token][dim], slope);
    }
}
for (int token = 0; token < Vocab; token++)
{
    for (int dim = 0; dim < Dim; dim++)
    {
        Show("W " + words[token] + " " + dim, outputWeights[token][dim], dScore[token] * hidden[dim]);
    }
    Show("b " + words[token], outputBias[token], dScore[token]);
}

// Train from the same initial weights on every pair.
double[][] trainE = CopyMatrix(embedding);
double[][] trainW = CopyMatrix(outputWeights);
double[] trainB = [outputBias[0], outputBias[1], outputBias[2], outputBias[3]];
double[] satBefore = [trainE[3][0], trainE[3][1]];

double MeanLoss()
{
    double total = 0;
    int count = 0;
    foreach (int[] sentence in sentences)
    {
        for (int i = 0; i < sentence.Length - 1; i++)
        {
            double[] h = [trainE[sentence[i]][0], trainE[sentence[i]][1]];
            double[] z = Scores(h, trainW, trainB);
            double[] p = Softmax(z, out _, out _, out _, out _);
            total += -Math.Log(p[sentence[i + 1]]);
            count++;
        }
    }
    return total / count;
}

void Apply(int inp, int tgt)
{
    double[] h = [trainE[inp][0], trainE[inp][1]];
    double[] z = Scores(h, trainW, trainB);
    double[] p = Softmax(z, out _, out _, out _, out _);
    var dl = new double[Vocab];
    var dh = new double[Dim];
    for (int token = 0; token < Vocab; token++)
    {
        dl[token] = p[token] - (token == tgt ? 1 : 0);
        for (int dim = 0; dim < Dim; dim++)
        {
            dh[dim] += dl[token] * trainW[token][dim];
        }
    }
    for (int token = 0; token < Vocab; token++)
    {
        for (int dim = 0; dim < Dim; dim++)
        {
            trainW[token][dim] -= LearningRate * dl[token] * h[dim];
        }
        trainB[token] -= LearningRate * dl[token];
    }
    for (int dim = 0; dim < Dim; dim++)
    {
        trainE[inp][dim] -= LearningRate * dh[dim];
    }
}

var losses = new List<double>();
Console.WriteLine("Training");
Console.WriteLine("  learning rate = " + F(LearningRate));
Console.WriteLine("  epochs = " + Epochs);
for (int epoch = 0; epoch < Epochs; epoch++)
{
    losses.Add(MeanLoss());
    foreach (int[] sentence in sentences)
    {
        for (int i = 0; i < sentence.Length - 1; i++)
        {
            Apply(sentence[i], sentence[i + 1]);
        }
    }
}
for (int epoch = 0; epoch < Epochs; epoch++)
{
    if (epoch < 6 || epoch % 5 == 0 || epoch == Epochs - 1)
    {
        Console.WriteLine("  epoch " + epoch + "  average loss " + F6(losses[epoch]));
    }
}

Console.WriteLine("Embedding of sat before training: " + F6(satBefore[0]) + " " + F6(satBefore[1]));
Console.WriteLine("Embedding of sat after training:  " + F6(trainE[3][0]) + " " + F6(trainE[3][1]));

Console.WriteLine("Final embeddings");
for (int token = 0; token < Vocab; token++)
{
    Console.WriteLine("  " + words[token] + "  " + F6(trainE[token][0]) + " " + F6(trainE[token][1]));
}
Console.WriteLine("Final output weights and bias");
for (int token = 0; token < Vocab; token++)
{
    Console.WriteLine(
        "  " + words[token] + "  " + F6(trainW[token][0]) + " " + F6(trainW[token][1]) +
        "  bias " + F6(trainB[token]));
}

Console.WriteLine("Probabilities after training");
for (int token = 0; token < Vocab; token++)
{
    double[] h = [trainE[token][0], trainE[token][1]];
    double[] z = Scores(h, trainW, trainB);
    double[] p = Softmax(z, out _, out _, out _, out _);
    PrintProbs("  after " + words[token], p);
}

Console.WriteLine("Generated text, starting from the");
int current = 0;
var generated = new List<string> { words[current] };
for (int step = 0; step < 2; step++)
{
    double[] h = [trainE[current][0], trainE[current][1]];
    double[] z = Scores(h, trainW, trainB);
    double[] p = Softmax(z, out _, out _, out _, out _);
    int next = ArgMax(p);
    Console.WriteLine(
        "  after " + words[current] + " choose " + words[next] +
        " with probability " + F6(p[next]));
    generated.Add(words[next]);
    current = next;
}
Console.WriteLine("  sentence: " + string.Join(" ", generated));

string? dumpPath = null;
for (int i = 0; i < args.Length; i++)
{
    if (args[i] == "--dump" && i + 1 < args.Length) dumpPath = args[i + 1];
}
if (dumpPath is not null)
{
    var lines = new List<string> { "LOSS" };
    foreach (double value in losses) lines.Add(F6(value));
    lines.Add("PROBS");
    for (int token = 0; token < Vocab; token++)
    {
        double[] h = [trainE[token][0], trainE[token][1]];
        double[] z = Scores(h, trainW, trainB);
        double[] p = Softmax(z, out _, out _, out _, out _);
        lines.Add(words[token] + " " + string.Join(" ", p.Select(F6)));
    }
    // Probabilities of the hand-step example, before training.
    double[] h0 = [embedding[1][0], embedding[1][1]];
    double[] z0 = Scores(h0, outputWeights, outputBias);
    double[] p0 = Softmax(z0, out _, out _, out _, out _);
    lines.Add("BEFORE cat " + string.Join(" ", p0.Select(F6)));
    File.WriteAllLines(dumpPath, lines);
    Console.WriteLine("Wrote " + dumpPath);
}
