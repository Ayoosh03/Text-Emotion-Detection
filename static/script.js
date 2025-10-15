document.getElementById('predictBtn').addEventListener('click', () => {
  const text = document.getElementById('inputText').value;
  if (text.trim() === '') {
    alert('Please enter some text.');
    return;
  }
  
  fetch('/predict', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ text })
  })
  .then(response => response.json())
  .then(data => {
    document.getElementById('result').innerText = data.emotion;
  })
  .catch(error => {
    console.error('Error:', error);
  });
});
