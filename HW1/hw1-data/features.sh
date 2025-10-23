total=0
for i in 3 4 5 6 7 8 10; do
  count=$(tail -n +2 income.train.5k.csv | cut -f $i -d ',' | sort | uniq | wc -l)
  echo "Field $i: $count features"
  total=$((total + count))
done
echo "Total categorical features: $total"
# Add 2 for the numerical fields (age and hours-per-week)
echo "Total features including numerical: $((total + 2))"

