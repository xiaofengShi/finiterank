document.querySelectorAll('.code').forEach(function (block) {
  var button = block.querySelector('.copy');
  var label = button.textContent;
  button.addEventListener('click', function () {
    navigator.clipboard.writeText(block.querySelector('code').textContent).then(function () {
      button.textContent = button.dataset.done;
      setTimeout(function () { button.textContent = label; }, 1500);
    });
  });
});
