
import java.io.IOException;

import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.fs.Path;
import org.apache.hadoop.io.LongWritable;
import org.apache.hadoop.io.NullWritable;
import org.apache.hadoop.io.Text;
import org.apache.hadoop.io.Writable;
import org.apache.hadoop.mapreduce.Job;
import org.apache.hadoop.mapreduce.Mapper;
import org.apache.hadoop.mapreduce.Reducer;
import org.apache.hadoop.mapreduce.lib.input.FileInputFormat;
import org.apache.hadoop.mapreduce.lib.output.FileOutputFormat;

public class ARDriver {

    // Stores the sum of ratings and the number of ratings.
    public static class SumCountWritable implements Writable {

        private double sum;
        private long count;

        public SumCountWritable() {
            this.sum = 0.0;
            this.count = 0;
        }

        public SumCountWritable(double sum, long count) {
            this.sum = sum;
            this.count = count;
        }

        public void set(double sum, long count) {
            this.sum = sum;
            this.count = count;
        }

        public double getSum() {
            return sum;
        }

        public long getCount() {
            return count;
        }

        public void add(double value, long number) {
            this.sum += value;
            this.count += number;
        }

        @Override
        public void write(java.io.DataOutput out) throws IOException {
            out.writeDouble(sum);
            out.writeLong(count);
        }

        @Override
        public void readFields(java.io.DataInput in) throws IOException {
            sum = in.readDouble();
            count = in.readLong();
        }
    }

    // Mapper
    public static class ARMapper
            extends Mapper<LongWritable, Text, Text, SumCountWritable> {

        private final Text outputKey = new Text();
        private final SumCountWritable outputValue =
                new SumCountWritable();

        @Override
        protected void map(LongWritable key, Text value, Context context)
                throws IOException, InterruptedException {

            String line = value.toString();

            // Skip CSV header.
            if (key.get() == 0 || line.startsWith("link,name,")) {
                return;
            }

            String[] fields = parseCSV(line);

            // Required columns:
            // genre = index 4
            // type = index 9
            // imdb_rating = index 11

            if (fields.length <= 11) {
                return;
            }

            String genre = fields[4].trim();
            String type = fields[9].trim();
            String ratingString = fields[11].trim();

            // Skip missing genres and ratings.
            if (genre.isEmpty() || genre.equalsIgnoreCase("null")
                    || ratingString.isEmpty()) {
                return;
            }

            // Use only the first genre.
            genre = genre.split(",", 2)[0].trim();

            if (genre.isEmpty()) {
                return;
            }

            // Normalize TV Show to TV.
            if (type.equalsIgnoreCase("TV Show")) {
                type = "TV";
            } else if (!type.equalsIgnoreCase("Movie")) {
                return;
            }

            try {
                double rating = Double.parseDouble(ratingString);

                // Ignore invalid rating values.
                if (Double.isNaN(rating) || Double.isInfinite(rating)) {
                    return;
                }

                // Separate groups by type and genre.
                outputKey.set(type + "\u0001" + genre);
                outputValue.set(rating, 1);

                context.write(outputKey, outputValue);

            } catch (NumberFormatException e) {
                // Skip invalid ratings.
            }
        }

        // Handles commas inside quoted CSV fields.
        private String[] parseCSV(String line) {

            java.util.List<String> fields =
                    new java.util.ArrayList<String>();

            StringBuilder field = new StringBuilder();
            boolean insideQuotes = false;

            for (int i = 0; i < line.length(); i++) {
                char c = line.charAt(i);

                if (c == '"') {
                    if (insideQuotes && i + 1 < line.length()
                            && line.charAt(i + 1) == '"') {
                        field.append('"');
                        i++;
                    } else {
                        insideQuotes = !insideQuotes;
                    }
                } else if (c == ',' && !insideQuotes) {
                    fields.add(field.toString());
                    field.setLength(0);
                } else {
                    field.append(c);
                }
            }

            fields.add(field.toString());

            return fields.toArray(new String[fields.size()]);
        }
    }

    // Combiner
    // Combines sums and counts locally before sending data to reducers.
    public static class ARCombiner
            extends Reducer<Text, SumCountWritable,
            Text, SumCountWritable> {

        private final SumCountWritable result =
                new SumCountWritable();

        @Override
        protected void reduce(Text key,
                              Iterable<SumCountWritable> values,
                              Context context)
                throws IOException, InterruptedException {

            double totalSum = 0.0;
            long totalCount = 0;

            for (SumCountWritable value : values) {
                totalSum += value.getSum();
                totalCount += value.getCount();
            }

            result.set(totalSum, totalCount);
            context.write(key, result);
        }
    }

    // Reducer
    public static class ARReducer
            extends Reducer<Text, SumCountWritable,
            NullWritable, Text> {

        private final Text outputValue = new Text();

        @Override
        protected void reduce(Text key,
                              Iterable<SumCountWritable> values,
                              Context context)
                throws IOException, InterruptedException {

            double totalSum = 0.0;
            long totalCount = 0;

            for (SumCountWritable value : values) {
                totalSum += value.getSum();
                totalCount += value.getCount();
            }

            if (totalCount == 0) {
                return;
            }

            double average = totalSum / totalCount;

            String[] parts = key.toString().split("\u0001", 2);

            String type = parts[0];
            String genre = parts[1];

            String result = String.format(
                    java.util.Locale.US,
                    "%s, %s, %.2f",
                    type,
                    genre,
                    average
            );

            outputValue.set(result);
            context.write(NullWritable.get(), outputValue);
        }
    }

    // Driver
    public static void main(String[] args) throws Exception {

        Configuration conf = new Configuration();

        Job job = Job.getInstance(conf, "Average Rating by Genre");

        job.setJarByClass(ARDriver.class);

        job.setMapperClass(ARMapper.class);
        job.setCombinerClass(ARCombiner.class);
        job.setReducerClass(ARReducer.class);

        job.setMapOutputKeyClass(Text.class);
        job.setMapOutputValueClass(SumCountWritable.class);

        job.setOutputKeyClass(NullWritable.class);
        job.setOutputValueClass(Text.class);

        job.setNumReduceTasks(1);

        Path inputPath = new Path(
                args.length >= 1 ? args[0] : "/input/movies/mds.csv"
        );

        Path outputPath = new Path(
                args.length >= 2 ? args[1] : "/output/genre-average"
        );

        FileInputFormat.addInputPath(job, inputPath);
        FileOutputFormat.setOutputPath(job, outputPath);

        System.exit(job.waitForCompletion(true) ? 0 : 1);
    }
}
