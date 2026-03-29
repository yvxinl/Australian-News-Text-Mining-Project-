import shutil

from pyspark import SparkContext, SparkConf
import sys
import math

class Project2:

    def run(self, inputPath, outputPath, stopwords, k):
        import os
        import shutil
        if os.path.exists(outputPath):
            shutil.rmtree(outputPath)
        conf = SparkConf().setAppName("project2_rdd").setMaster("local")
        sc = SparkContext(conf=conf)

        # Read input file
        lines = sc.textFile(inputPath)

        # Parse lines into (year, terms)
        def parse_line(line):
            parts = line.strip().split(',', 1)
            if len(parts) != 2:
                return None
            date_part, terms_part = parts
            year = date_part[:4]
            terms = terms_part.strip().split(' ')
            return (year, terms)

        parsed_lines = lines.map(parse_line).filter(lambda x: x is not None)

        # Compute global term counts
        terms_rdd = parsed_lines.flatMap(lambda x: x[1])
        term_counts = terms_rdd.map(lambda term: (term, 1)).reduceByKey(lambda a, b: a + b)

        # Get top-n frequent terms
        n = int(stopwords)
        sorted_term_counts = term_counts.sortBy(lambda x: (-x[1], x[0]))
        top_n_terms = sorted_term_counts.map(lambda x: x[0]).take(n)

        # Broadcast top-n terms
        top_n_terms_set = set(top_n_terms)
        top_n_terms_bc = sc.broadcast(top_n_terms_set)

        # Filter out top-n terms from parsed_lines
        def filter_terms(record):
            year, terms = record
            filtered_terms = [t for t in terms if t not in top_n_terms_bc.value]
            return (year, filtered_terms)

        filtered_parsed_lines = parsed_lines.map(filter_terms)

        # Compute term frequency per year
        year_term_pairs = filtered_parsed_lines.flatMap(lambda x: [((x[0], t), 1) for t in x[1]])
        term_freq_in_year = year_term_pairs.reduceByKey(lambda a, b: a + b)

        # Compute total headlines per year
        number_of_headlines_in_year = filtered_parsed_lines.map(lambda x: (x[0], 1)).reduceByKey(lambda a, b: a + b)
        headlines_in_year_dict = number_of_headlines_in_year.collectAsMap()
        headlines_in_year_bc = sc.broadcast(headlines_in_year_dict)

        # Compute number of headlines per year having term t
        def get_year_term_in_docs(record):
            year, terms = record
            unique_terms = set(terms)
            return [((year, t), 1) for t in unique_terms]

        year_term_in_docs = filtered_parsed_lines.flatMap(get_year_term_in_docs)
        number_of_headlines_in_year_having_t = year_term_in_docs.reduceByKey(lambda a, b: a + b)

        # Compute TF(t, y)
        tf_rdd = term_freq_in_year.map(lambda x: (x[0], math.log10(x[1])))

        # Join TF and doc_freq
        tf_with_doc_freq = tf_rdd.join(number_of_headlines_in_year_having_t)

        # Compute Weight(t, y)
        def compute_weight(record):
            (year, term), (tf, doc_freq) = record
            total_headlines = headlines_in_year_bc.value[year]
            idf = math.log10(total_headlines / doc_freq)
            weight = tf * idf
            return (term, (weight, 1))  # (term, (weight, count))

        term_weight_counts = tf_with_doc_freq.map(compute_weight)

        # Compute average weight per term
        term_weight_sums = term_weight_counts.reduceByKey(lambda a, b: (a[0] + b[0], a[1] + b[1]))
        term_avg_weights = term_weight_sums.mapValues(lambda x: x[0] / x[1])

        # Sort by average weight descending, then term alphabetically
        sorted_terms = term_avg_weights.sortBy(lambda x: (-x[1], x[0]))

        # Get top-k terms
        k = int(k)
        top_k_terms = sorted_terms.take(k)

        # Format output
        formatted_output = ["{}\t{:.9f}".format(term, weight) for term, weight in top_k_terms]

        # Save output
        output_rdd = sc.parallelize(formatted_output)
        output_rdd.coalesce(1).saveAsTextFile(outputPath)

        sc.stop()


if __name__ == "__main__":
    if len(sys.argv) != 5:
        print("Wrong arguments")
        sys.exit(-1)
    Project2().run(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4])
