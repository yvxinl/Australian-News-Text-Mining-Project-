from pyspark.sql.session import SparkSession
from pyspark.sql.functions import *
from pyspark.sql.types import *
import sys


class Project2:
    def run(self, inputPath, outputPath, stopwords, k):
        spark = SparkSession.builder.master("local").appName("project2_df").getOrCreate()

        # Read input file
        lines_df = spark.read.text(inputPath)

        # Parse lines into date and terms
        lines_df = lines_df.withColumn('date_terms', split('value', ',', 2)) \
                           .withColumn('date', col('date_terms')[0]) \
                           .withColumn('terms', col('date_terms')[1]) \
                           .drop('value', 'date_terms')

        # Extract year from date
        lines_df = lines_df.withColumn('year', substring('date', 1, 4))

        # Split terms into array
        lines_df = lines_df.withColumn('terms_array', split('terms', ' '))

        # Compute global term counts
        terms_df = lines_df.select(explode('terms_array').alias('term'))
        term_counts_df = terms_df.groupBy('term').count()

        # Get top-n frequent terms
        n = int(stopwords)
        sorted_term_counts_df = term_counts_df.orderBy(desc('count'), 'term')
        top_n_terms = [row['term'] for row in sorted_term_counts_df.limit(n).collect()]
        top_n_terms_set = set(top_n_terms)

        # Define UDF to filter terms
        filter_terms_udf = udf(lambda terms: [t for t in terms if t not in top_n_terms_set], ArrayType(StringType()))

        # Filter out top-n terms
        filtered_lines_df = lines_df.withColumn('filtered_terms', filter_terms_udf('terms_array'))

        # Assign unique headline ID
        filtered_lines_df = filtered_lines_df.withColumn('headline_id', monotonically_increasing_id())

        # Explode filtered terms
        headline_terms_df = filtered_lines_df.select('headline_id', 'year', explode('filtered_terms').alias('term'))

        # Compute term frequencies per year
        term_freq_df = headline_terms_df.groupBy('year', 'term').count().withColumnRenamed('count', 'tf')

        # Compute total headlines per year
        headlines_per_year_df = filtered_lines_df.groupBy('year').count().withColumnRenamed('count', 'total_headlines')

        # Compute number of headlines per year having term t
        headlines_with_term_df = headline_terms_df.groupBy('year', 'term').agg(countDistinct('headline_id').alias('doc_freq'))

        # Compute TF
        tf_df = term_freq_df.withColumn('tf', log10('tf'))

        # Join TF and doc_freq
        tf_idf_df = tf_df.join(headlines_with_term_df, ['year', 'term'])

        # Join total_headlines
        tf_idf_df = tf_idf_df.join(headlines_per_year_df, ['year'])

        # Compute IDF
        tf_idf_df = tf_idf_df.withColumn('idf', log10(tf_idf_df['total_headlines'] / tf_idf_df['doc_freq']))

        # Compute Weight
        tf_idf_df = tf_idf_df.withColumn('weight', tf_idf_df['tf'] * tf_idf_df['idf'])

        # Compute average weight per term
        term_weights_df = tf_idf_df.groupBy('term').agg(avg('weight').alias('avg_weight'))

        # Sort by average weight descending, then term alphabetically
        sorted_terms_df = term_weights_df.orderBy(desc('avg_weight'), 'term')

        # Get top-k terms
        k = int(k)
        top_k_terms_df = sorted_terms_df.limit(k)

        # Format output
        output_df = top_k_terms_df.select('term', format_string('%.9f', 'avg_weight').alias('avg_weight'))
        output_df = output_df.withColumn('output', concat_ws('\t', 'term', 'avg_weight'))

        # Save output
        output_rdd = output_df.select('output').rdd.map(lambda row: row['output'])
        output_rdd.coalesce(1).saveAsTextFile(outputPath)

        spark.stop()


if __name__ == "__main__":
    if len(sys.argv) != 5:
        print("Wrong arguments")
        sys.exit(-1)
    Project2().run(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4])
