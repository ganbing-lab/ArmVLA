// Render the vector artwork at build time. The launcher needs no WPF runtime code.
using System;
using System.IO;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Markup;
using System.Windows.Media;
using System.Windows.Media.Imaging;

static class IconBuilder
{
    static RenderTargetBitmap Render(Canvas art)
    {
        var size = new Size(art.Width, art.Height);
        art.Measure(size);
        art.Arrange(new Rect(size));
        art.UpdateLayout();
        var image = new RenderTargetBitmap(1024, 1024, 384, 384, PixelFormats.Pbgra32);
        image.Render(art);
        return image;
    }

    static byte[] Png(BitmapSource image, int pixels)
    {
        var scale = new ScaleTransform((double)pixels / image.PixelWidth, (double)pixels / image.PixelHeight);
        var encoder = new PngBitmapEncoder();
        encoder.Frames.Add(BitmapFrame.Create(new TransformedBitmap(image, scale)));
        using (var buffer = new MemoryStream())
        {
            encoder.Save(buffer);
            return buffer.ToArray();
        }
    }

    [STAThread]
    static void Main(string[] args)
    {
        var art = (Canvas)XamlReader.Parse(File.ReadAllText(args[0]));
        var large = Render(art);
        // Keep the centres of the smaller joints solid at taskbar sizes.
        foreach (FrameworkElement element in art.Children)
            if (Equals(element.Tag, "Detail")) element.Visibility = Visibility.Collapsed;
        var small = Render(art);
        int[] sizes = { 16, 20, 24, 32, 40, 48, 64, 96, 128, 256 };
        var frames = Array.ConvertAll(sizes, n => Png(n < 32 ? small : large, n));
        using (var file = new BinaryWriter(File.Create(args[1])))
        {
            // ICONDIR followed by one 16-byte ICONDIRENTRY per PNG. Zero encodes 256px.
            file.Write((ushort)0);
            file.Write((ushort)1);
            file.Write((ushort)sizes.Length);
            int offset = 6 + sizes.Length * 16;
            for (int i = 0; i < sizes.Length; i++)
            {
                file.Write((byte)(sizes[i] % 256));
                file.Write((byte)(sizes[i] % 256));
                file.Write((ushort)0);
                file.Write((ushort)1);
                file.Write((ushort)32);
                file.Write(frames[i].Length);
                file.Write(offset);
                offset += frames[i].Length;
            }
            foreach (var frame in frames) file.Write(frame);
        }
        File.WriteAllBytes(Path.ChangeExtension(args[1], ".mark.png"), frames[Array.IndexOf(sizes, 128)]);
        File.WriteAllBytes(Path.ChangeExtension(args[1], ".png"), Png(large, 512));
    }
}
