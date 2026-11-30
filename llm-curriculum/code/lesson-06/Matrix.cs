// A small matrix type. No library. Rows and columns are counted from 0.

using System.Globalization;

sealed class Matrix
{
    readonly double[,] cells;

    public int Rows => cells.GetLength(0);
    public int Cols => cells.GetLength(1);

    public Matrix(double[,] cells)
    {
        this.cells = cells;
    }

    public static Matrix FromRows(params double[][] rows)
    {
        int rowCount = rows.Length;
        int colCount = rows[0].Length;
        var cells = new double[rowCount, colCount];
        for (int row = 0; row < rowCount; row++)
        {
            for (int col = 0; col < colCount; col++)
            {
                cells[row, col] = rows[row][col];
            }
        }
        return new Matrix(cells);
    }

    public static string F(double x) =>
        (x == 0 ? 0 : x).ToString("0.######", CultureInfo.InvariantCulture);

    public double At(int row, int col) => cells[row, col];

    public string ShapeText() => Rows + "x" + Cols;

    public bool LinesUpWith(Matrix right) => Cols == right.Rows;

    public Matrix Multiply(Matrix right)
    {
        if (!LinesUpWith(right))
        {
            throw new InvalidOperationException(
                ShapeText() + " times " + right.ShapeText() + " does not line up");
        }

        var result = new double[Rows, right.Cols];
        for (int row = 0; row < Rows; row++)
        {
            for (int col = 0; col < right.Cols; col++)
            {
                double sum = 0;
                for (int k = 0; k < Cols; k++)
                {
                    sum += cells[row, k] * right.cells[k, col];
                }
                result[row, col] = sum;
            }
        }
        return new Matrix(result);
    }

    public Matrix Add(Matrix other)
    {
        var result = new double[Rows, Cols];
        for (int row = 0; row < Rows; row++)
        {
            for (int col = 0; col < Cols; col++)
            {
                result[row, col] = cells[row, col] + other.cells[row, col];
            }
        }
        return new Matrix(result);
    }

    // Add one column to every column. That is how a bias meets a batch.
    public Matrix AddToEachColumn(Matrix column)
    {
        var result = new double[Rows, Cols];
        for (int row = 0; row < Rows; row++)
        {
            for (int col = 0; col < Cols; col++)
            {
                result[row, col] = cells[row, col] + column.cells[row, 0];
            }
        }
        return new Matrix(result);
    }

    public Matrix Subtract(Matrix other)
    {
        var result = new double[Rows, Cols];
        for (int row = 0; row < Rows; row++)
        {
            for (int col = 0; col < Cols; col++)
            {
                result[row, col] = cells[row, col] - other.cells[row, col];
            }
        }
        return new Matrix(result);
    }

    public Matrix Scale(double factor)
    {
        var result = new double[Rows, Cols];
        for (int row = 0; row < Rows; row++)
        {
            for (int col = 0; col < Cols; col++)
            {
                result[row, col] = cells[row, col] * factor;
            }
        }
        return new Matrix(result);
    }

    public Matrix MultiplyElements(Matrix other)
    {
        var result = new double[Rows, Cols];
        for (int row = 0; row < Rows; row++)
        {
            for (int col = 0; col < Cols; col++)
            {
                result[row, col] = cells[row, col] * other.cells[row, col];
            }
        }
        return new Matrix(result);
    }

    public Matrix Map(Func<double, double> rule)
    {
        var result = new double[Rows, Cols];
        for (int row = 0; row < Rows; row++)
        {
            for (int col = 0; col < Cols; col++)
            {
                result[row, col] = rule(cells[row, col]);
            }
        }
        return new Matrix(result);
    }

    public Matrix Transpose()
    {
        var result = new double[Cols, Rows];
        for (int row = 0; row < Rows; row++)
        {
            for (int col = 0; col < Cols; col++)
            {
                result[col, row] = cells[row, col];
            }
        }
        return new Matrix(result);
    }

    public void Write(string title)
    {
        Console.WriteLine(title + "  shape " + ShapeText());
        for (int row = 0; row < Rows; row++)
        {
            var parts = new string[Cols];
            for (int col = 0; col < Cols; col++)
            {
                parts[col] = F(cells[row, col]);
            }
            Console.WriteLine("  " + string.Join("  ", parts));
        }
    }
}
